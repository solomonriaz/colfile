"""A file format for tables that lets you read only the parts you need.

A table is stored column by column, and each column is cut into pages. The end of the file says where every
page is, and the smallest and largest value in it. So a question about one column reads only that column,
and of it only the pages that can hold an answer.

Where a page ends is decided by the values themselves. If rows are inserted or deleted, only the pages
around them change, and a store that keeps every version of the file finds the other pages again.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import struct
import zlib
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple, TypeVar

import numpy as np

if TYPE_CHECKING:
    from typing_extensions import Self

MAGIC = b"COLF"
MAX_PAGE_ROWS = 1 << 18  # whatever a file says, no page holds more rows
MAX_PAGE_BYTES = 1 << 28
WINDOW = 16  # how many values decide about one possible end of a page
LONGEST = 64  # longer texts are not kept as the largest value of a page
U64 = np.uint64
T = TypeVar("T", bound="Table")
OPS: dict[str, Callable[[Any, Any], Any]] = {
    "==": lambda a, b: a == b,
    "!=": lambda a, b: a != b,
    "<": lambda a, b: a < b,
    "<=": lambda a, b: a <= b,
    ">": lambda a, b: a > b,
    ">=": lambda a, b: a >= b,
}


def _kind(values: Any) -> tuple[str, np.ndarray]:
    """The type of a column, and its values as an array of that type."""
    array = values if isinstance(values, np.ndarray) else np.asarray(values)
    if array.ndim != 1:
        raise TypeError("a column has to be one list of values")
    if array.dtype == bool:
        return "bool", array
    if array.dtype.kind in "iu":
        if array.dtype == np.uint64 and len(array) and array.max() >= 2**63:
            raise TypeError("numbers have to fit into 64 bits with a sign")
        return "int", array.astype(np.int64)
    if array.dtype.kind == "f":
        return "float", np.ascontiguousarray(array, dtype=np.float64)
    items = np.empty(len(array), dtype=object)
    items[:] = list(values)
    if all(v is None or isinstance(v, str) for v in items):
        return "str", items
    raise TypeError("a column holds numbers, booleans, or texts and None")


def _mix(x: np.ndarray) -> np.ndarray:
    """splitmix64: every bit of the result depends on every bit of x."""
    x = x.astype(U64) + U64(0x9E3779B97F4A7C15)
    x = (x ^ (x >> U64(30))) * U64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> U64(27))) * U64(0x94D049BB133111EB)
    return x ^ (x >> U64(31))


def _text(value: str | None) -> bytes:
    return b"" if value is None else value.encode("utf-8", "surrogatepass")


def _hashes(kind: str, values: np.ndarray) -> np.ndarray:
    if kind == "str":
        digests = b"".join(hashlib.blake2b(b"\0" if v is None else b"\1" + _text(v), digest_size=8).digest() for v in values)  # fmt: skip
        return np.frombuffer(digests, dtype="<u8").astype(U64)
    return _mix(values.astype(np.int64).view(U64) if kind == "bool" else values.view(U64))


def _ends(hashes: np.ndarray, target: int, by_content: bool) -> list[int]:
    """Where the pages end. With `by_content`, a page ends after a value whose last WINDOW values have a
    certain look. No page has fewer than a quarter of `target` rows (but the last) or more than four times
    of it. Before `target` rows an end needs more zero bits, and after it fewer, so most pages have about
    `target` rows. This is how FastCDC cuts bytes."""
    n = len(hashes)
    if not by_content:
        return [*range(target, n, target), n] if n else []
    rolled = hashes.copy()
    for k in range(1, WINDOW):
        part = hashes[:-k]
        rolled[k:] ^= (part << U64(k)) | (part >> U64(64 - k))
    bits = target.bit_length() - 1
    hard = np.nonzero(rolled >> U64(64 - (bits + 2)) == 0)[0] + 1
    easy = np.nonzero(rolled >> U64(64 - max(bits - 2, 1)) == 0)[0] + 1
    ends, start = [], 0
    while n - start > target // 4:
        end = min(start + 4 * target, n)
        i = np.searchsorted(hard, start + target // 4)
        if i < len(hard) and hard[i] < min(start + target, end):
            end = int(hard[i])
        else:
            i = np.searchsorted(easy, start + target)
            if i < len(easy) and easy[i] < end:
                end = int(easy[i])
        ends.append(end)
        start = end
    if start < n:
        ends.append(n)
    return ends


def _pack(values: np.ndarray) -> bytes:
    """Numbers from 0 up, each in as many bits as the largest one needs."""
    values = values.astype(U64)
    width = int(values.max()).bit_length() if len(values) else 0
    if not width:
        return b"\0"
    bits = np.unpackbits(values.astype("<u8").view(np.uint8).reshape(-1, 8), axis=1, bitorder="little")  # fmt: skip
    return bytes([width]) + np.packbits(bits[:, :width].reshape(-1), bitorder="little").tobytes()


class _Cursor:
    """Reads a page, and refuses anything that goes beyond it."""

    def __init__(self, data: bytes) -> None:
        self.data, self.at = memoryview(data), 0

    def take(self, size: int) -> memoryview:
        if size < 0 or self.at + size > len(self.data):
            raise ValueError("a page is damaged")
        self.at += size
        return self.data[self.at - size : self.at]

    def number(self) -> int:
        return struct.unpack("<Q", self.take(8))[0]

    def count(self, most: int) -> int:
        n = self.number()
        if n > most:
            raise ValueError("a page is damaged")
        return n

    def packed(self, count: int) -> np.ndarray:
        width = self.take(1)[0]
        if width > 64:
            raise ValueError("a page is damaged")
        if not width:
            return np.zeros(count, dtype=U64)
        bits = np.unpackbits(np.frombuffer(self.take((count * width + 7) // 8), np.uint8), count=count * width, bitorder="little")  # fmt: skip
        full = np.zeros((count, 64), dtype=np.uint8)
        full[:, :width] = bits.reshape(count, width)
        return np.packbits(full, axis=1, bitorder="little").view("<u8").reshape(count).astype(U64)

    def end(self) -> None:
        if self.at != len(self.data):
            raise ValueError("a page is damaged")


def _runs(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    starts = np.r_[0, np.nonzero(values[1:] != values[:-1])[0] + 1] if len(values) else np.zeros(0, int)  # fmt: skip
    return starts, np.diff(np.r_[starts, len(values)])


def _lengths(c: _Cursor, count: int, rows: int) -> np.ndarray:
    lengths = c.packed(count)
    if (count and lengths.min() == 0) or int(lengths.sum(dtype=object)) != rows:
        raise ValueError("a page is damaged")
    return lengths.astype(np.int64)


def _zigzag(d: np.ndarray) -> np.ndarray:
    return ((d << 1) ^ (d >> 63)).view(U64)


def _unzigzag(z: np.ndarray) -> np.ndarray:
    return (z >> U64(1)) ^ (U64(0) - (z & U64(1)))


# The ways to write the values of a page. Each one has a function that writes and one that reads.
def _int_plain(v: np.ndarray) -> bytes:
    return v.astype("<i8").tobytes()


def _int_plain_read(c: _Cursor, n: int) -> np.ndarray:
    return np.frombuffer(c.take(8 * n), "<i8").astype(np.int64)


def _int_delta(v: np.ndarray) -> bytes:
    """The first number, and then the differences to the one before. Good for numbers that grow."""
    d = (v[1:].view(U64) - v[:-1].view(U64)).view(np.int64)
    return struct.pack("<q", v[0]) + _pack(_zigzag(d))


def _int_delta_read(c: _Cursor, n: int) -> np.ndarray:
    first = np.array([c.number()], dtype=U64)
    return np.cumsum(np.r_[first, _unzigzag(c.packed(n - 1))], dtype=U64).view(np.int64)


def _int_frame(v: np.ndarray) -> bytes:
    """The smallest number, and how far each one is above it."""
    low = v.min()
    return struct.pack("<q", low) + _pack(v.view(U64) - np.int64(low).view(U64))


def _int_frame_read(c: _Cursor, n: int) -> np.ndarray:
    low = U64(c.number())
    return (c.packed(n) + low).view(np.int64)


def _int_dict(v: np.ndarray) -> bytes:
    """Each different number once, and for each row which one it is."""
    unique, which = np.unique(v, return_inverse=True)
    return struct.pack("<Q", len(unique)) + unique.astype("<i8").tobytes() + _pack(which)


def _int_dict_read(c: _Cursor, n: int) -> np.ndarray:
    unique = _int_plain_read(c, c.count(n))
    which = c.packed(n)
    if n and int(which.max()) >= len(unique):
        raise ValueError("a page is damaged")
    return unique[which.astype(np.int64)]


def _int_runs(v: np.ndarray) -> bytes:
    """A number and how often it comes in a row."""
    starts, lengths = _runs(v)
    return struct.pack("<Q", len(starts)) + _int_best(v[starts])[1] + _pack(lengths)


def _int_runs_read(c: _Cursor, n: int) -> np.ndarray:
    count = c.count(n)
    values = _int_any_read(c, count)
    return np.repeat(values, _lengths(c, count, n))


def _float_plain(v: np.ndarray) -> bytes:
    return v.astype("<f8").tobytes()


def _float_plain_read(c: _Cursor, n: int) -> np.ndarray:
    return np.frombuffer(c.take(8 * n), "<f8").astype(np.float64)


def _float_split(v: np.ndarray) -> bytes:
    """First byte 0 of every number, then byte 1 of every number, and so on. The bytes with the sign and the
    exponent are often alike, and then they compress well."""
    return np.ascontiguousarray(v.astype("<f8").view(np.uint8).reshape(-1, 8).T).tobytes()


def _float_split_read(c: _Cursor, n: int) -> np.ndarray:
    parts = np.frombuffer(c.take(8 * n), np.uint8).reshape(8, n)
    return np.ascontiguousarray(parts.T).view("<f8").reshape(n).astype(np.float64)


def _float_decimal(v: np.ndarray) -> bytes | None:
    """Numbers with few decimals, such as prices, as whole numbers and a power of ten. Only if every bit
    comes back."""
    if not np.all(np.isfinite(v)):
        return None
    for power in range(9):
        whole = np.round(v * 10.0**power)
        if np.all(np.abs(whole) < 2**52):
            whole = whole.astype(np.int64)  # The way back is the same as in reading.
            if np.array_equal((whole.astype(np.float64) / 10.0**power).view(U64), v.view(U64)):
                return bytes([power]) + _int_best(whole)[1]
    return None


def _float_decimal_read(c: _Cursor, n: int) -> np.ndarray:
    power = c.take(1)[0]
    if power > 8:
        raise ValueError("a page is damaged")
    return _int_any_read(c, n).astype(np.float64) / 10.0**power


def _float_dict(v: np.ndarray) -> bytes:
    unique, which = np.unique(v.view(U64), return_inverse=True)
    return struct.pack("<Q", len(unique)) + unique.astype("<u8").tobytes() + _pack(which)


def _float_dict_read(c: _Cursor, n: int) -> np.ndarray:
    unique = np.frombuffer(c.take(8 * c.count(n)), "<u8").astype(U64)
    which = c.packed(n)
    if n and int(which.max()) >= len(unique):
        raise ValueError("a page is damaged")
    return unique[which.astype(np.int64)].view(np.float64)


def _str_plain(v: np.ndarray) -> bytes:
    """Which rows are None, the length of each text, then all texts."""
    parts = [_text(s) for s in v]
    nulls = np.array([s is None for s in v])
    head = np.packbits(nulls, bitorder="little").tobytes() if nulls.any() else b""
    return bytes([bool(head)]) + head + _pack(np.array([len(p) for p in parts])) + b"".join(parts)


def _str_plain_read(c: _Cursor, n: int) -> np.ndarray:
    flag = c.take(1)[0]
    if flag > 1:
        raise ValueError("a page is damaged")
    nulls = np.unpackbits(np.frombuffer(c.take((n + 7) // 8), np.uint8), count=n, bitorder="little").astype(bool) if flag else np.zeros(n, bool)  # fmt: skip
    lengths = c.packed(n)
    total = int(lengths.sum(dtype=object))
    if total > len(c.data) - c.at:
        raise ValueError("a page is damaged")
    data = bytes(c.take(total))
    ends = np.cumsum(lengths.astype(np.int64))
    out = np.empty(n, dtype=object)
    try:
        for i, (a, b) in enumerate(zip(np.r_[0, ends[:-1]].tolist(), ends.tolist())):
            out[i] = None if nulls[i] else data[a:b].decode("utf-8", "surrogatepass")
    except UnicodeDecodeError:
        raise ValueError("a page is damaged") from None
    return out


def _str_dict(v: np.ndarray) -> bytes:
    """Each different text once, in the order in which they first come, and for each row which one it is."""
    keys: dict[Any, int] = {}
    which = np.array([keys.setdefault(s, len(keys)) for s in v])
    unique = np.empty(len(keys), dtype=object)
    unique[:] = list(keys)
    return struct.pack("<Q", len(unique)) + _str_plain(unique) + _pack(which)


def _str_dict_read(c: _Cursor, n: int) -> np.ndarray:
    unique = _str_plain_read(c, c.count(n))
    which = c.packed(n)
    if n and int(which.max()) >= len(unique):
        raise ValueError("a page is damaged")
    return unique[which.astype(np.int64)]


def _str_runs(v: np.ndarray) -> bytes:
    keys: dict[Any, int] = {}
    which = np.array([keys.setdefault(s, len(keys)) for s in v])
    starts, lengths = _runs(which)
    return struct.pack("<Q", len(starts)) + _str_dict(v[starts]) + _pack(lengths)


def _str_runs_read(c: _Cursor, n: int) -> np.ndarray:
    count = c.count(n)
    return np.repeat(_str_dict_read(c, count), _lengths(c, count, n))


def _bool_bits(v: np.ndarray) -> bytes:
    return np.packbits(v, bitorder="little").tobytes()


def _bool_bits_read(c: _Cursor, n: int) -> np.ndarray:
    return np.unpackbits(np.frombuffer(c.take((n + 7) // 8), np.uint8), count=n, bitorder="little").astype(bool)  # fmt: skip


def _bool_runs(v: np.ndarray) -> bytes:
    starts, lengths = _runs(v)
    return struct.pack("<Q", len(starts)) + bytes([bool(v[0])]) + _pack(lengths)


def _bool_runs_read(c: _Cursor, n: int) -> np.ndarray:
    count = c.count(n)
    first = c.take(1)[0]
    if first > 1:
        raise ValueError("a page is damaged")
    values = (np.arange(count) + first) % 2 == 1
    return np.repeat(values, _lengths(c, count, n))


Way = tuple[Callable[[np.ndarray], "bytes | None"], Callable[[_Cursor, int], np.ndarray]]
WAYS: dict[str, dict[str, Way]] = {
    "int": {
        "plain": (_int_plain, _int_plain_read),
        "delta": (_int_delta, _int_delta_read),
        "frame": (_int_frame, _int_frame_read),
        "dict": (_int_dict, _int_dict_read),
        "runs": (_int_runs, _int_runs_read),
    },
    "float": {
        "plain": (_float_plain, _float_plain_read),
        "split": (_float_split, _float_split_read),
        "decimal": (_float_decimal, _float_decimal_read),
        "dict": (_float_dict, _float_dict_read),
    },
    "str": {
        "plain": (_str_plain, _str_plain_read),
        "dict": (_str_dict, _str_dict_read),
        "runs": (_str_runs, _str_runs_read),
    },
    "bool": {"bits": (_bool_bits, _bool_bits_read), "runs": (_bool_runs, _bool_runs_read)},
}
CHOICES = {kind: list(ways) for kind, ways in WAYS.items()}  # which ways `write` tries


def _int_best(v: np.ndarray) -> tuple[str, bytes]:
    """Numbers inside of another way, written in their shortest way, with a byte that says which."""
    options = ["plain", "frame", "dict"] + (["delta"] if len(v) > 1 else [])
    ways = {how: WAYS["int"][how][0](v) for how in options}
    how = min(ways, key=lambda h: len(ways[h]))  # type: ignore[arg-type]
    return how, bytes([list(WAYS["int"]).index(how)]) + ways[how]  # type: ignore[operator]


def _int_any_read(c: _Cursor, n: int) -> np.ndarray:
    names = list(WAYS["int"])
    which = c.take(1)[0]
    if which >= len(names) or names[which] == "runs":
        raise ValueError("a page is damaged")
    return WAYS["int"][names[which]][1](c, n)


def _encode(kind: str, values: np.ndarray, level: int) -> tuple[str, bytes]:
    """The way that gives the smallest page after compression."""
    best: tuple[int, str, bytes] | None = None
    for how in CHOICES[kind]:
        if how in ("delta", "runs") and len(values) < 2:
            continue
        payload = WAYS[kind][how][0](values)
        if payload is not None:
            size = len(zlib.compress(payload, 1)) if len(CHOICES[kind]) > 1 else 0
            if best is None or size < best[0]:
                best = (size, how, payload)
    assert best is not None
    return best[1], best[2]


class Page(NamedTuple):
    start: int  # the first row
    rows: int
    offset: int  # in the file
    length: int  # in the file
    size: int  # before compression
    how: str
    zipped: bool
    crc: int
    low: Any  # None if it is not known
    high: Any
    other: int  # rows that are not between low and high: None and NaN


def _statistics(kind: str, values: np.ndarray) -> tuple[Any, Any, int]:
    if kind == "str":
        texts = [v for v in values if v is not None]
        if not texts:
            return None, None, len(values)
        low, high = min(texts), max(texts)
        return low[:LONGEST], high if len(high) <= LONGEST else None, len(values) - len(texts)
    if kind == "float":
        normal = values[~np.isnan(values)]
        if not len(normal):
            return None, None, len(values)
        return float(normal.min()), float(normal.max()), len(values) - len(normal)
    if kind == "bool":
        return bool(values.min()), bool(values.max()), 0
    return int(values.min()), int(values.max()), 0


def write(path: str | os.PathLike, columns: Mapping[str, Any], target: int = 4096, by_content: bool = True, level: int = 6) -> None:  # fmt: skip
    """Writes a table: a dict from names to columns. A column is a list or an array of numbers or of
    booleans, or a list of texts and None. Pages have about `target` rows. The file is complete or not
    there: it is written under another name first."""
    if target < 16 or target & (target - 1) or 4 * target > MAX_PAGE_ROWS:
        raise ValueError(f"the target has to be a power of two from 16 to {MAX_PAGE_ROWS // 4}")
    data = {str(name): _kind(values) for name, values in columns.items()}
    lengths = {len(values) for _, values in data.values()}
    if len(lengths) > 1:
        raise ValueError("all columns need the same number of rows")
    rows = lengths.pop() if lengths else 0
    path = Path(path)
    other = path.with_name(path.name + ".part")
    footer: dict[str, Any] = {"rows": rows, "columns": []}
    try:
        with open(other, "wb") as file:
            file.write(MAGIC)
            offset = len(MAGIC)
            for name, (kind, values) in data.items():
                pages, start = [], 0
                for end in _ends(_hashes(kind, values), target, by_content):
                    part = values[start:end]
                    how, payload = _encode(kind, part, level)
                    stored = zlib.compress(payload, level)
                    zipped = len(stored) < len(payload)
                    stored = stored if zipped else payload
                    file.write(stored)
                    pages.append([end - start, offset, len(stored), len(payload), how, zipped, zlib.crc32(stored), *_statistics(kind, part)])  # fmt: skip
                    offset, start = offset + len(stored), end
                footer["columns"].append({"name": name, "kind": kind, "pages": pages})
            text = json.dumps(footer, separators=(",", ":")).encode()
            file.write(text + struct.pack("<QI", len(text), zlib.crc32(text)) + MAGIC)
            file.flush()
            os.fsync(file.fileno())
        os.replace(other, path)
    except BaseException:
        other.unlink(missing_ok=True)
        raise


def _damaged(test: bool, what: str = "the footer") -> None:
    if not test:
        raise ValueError(f"{what} is damaged")


class Table:
    """An open file. `read` gives columns, and `bytes_read` says how much of the file that needed.

    A small file can claim a huge table, as a small zip file can unpack into a huge one. So a table with more
    than `max_rows` rows is refused."""

    def __init__(self, path: str | os.PathLike, max_rows: int = 100_000_000) -> None:
        self.file = open(path, "rb")  # noqa: SIM115
        try:
            self._open(max_rows)
        except Exception:
            self.file.close()
            raise

    def _open(self, max_rows: int) -> None:
        size = os.fstat(self.file.fileno()).st_size
        _damaged(size >= 2 * len(MAGIC) + 12, "the file")
        self.file.seek(size - 12 - len(MAGIC))
        tail = self.file.read(12 + len(MAGIC))
        length, crc = struct.unpack("<QI", tail[:12])
        _damaged(tail[12:] == MAGIC and length <= size - 2 * len(MAGIC) - 12, "the file")
        end = size - 12 - len(MAGIC) - length
        self.file.seek(0)
        _damaged(self.file.read(len(MAGIC)) == MAGIC, "the file")
        self.file.seek(end)
        text = self.file.read(length)
        _damaged(zlib.crc32(text) == crc)
        self.bytes_read = len(MAGIC) + len(tail) + length
        try:
            footer = json.loads(text)
            self.rows = footer["rows"]
            self.kinds: dict[str, str] = {}
            self.pages: dict[str, list[Page]] = {}
            _damaged(type(self.rows) is int and 0 <= self.rows)
            for column in footer["columns"]:
                name, kind = column["name"], column["kind"]
                _damaged(type(name) is str and name not in self.kinds and kind in WAYS)
                self.kinds[name], self.pages[name], start = kind, [], 0
                for rows, offset, length, size, how, zipped, crc, low, high, other in column["pages"]:  # fmt: skip
                    numbers = (rows, offset, length, size, crc, other)
                    _damaged(all(type(x) is int for x in numbers) and type(zipped) is bool and how in WAYS[kind])  # fmt: skip
                    _damaged(0 < rows <= MAX_PAGE_ROWS and 0 <= other <= rows and 0 <= size <= MAX_PAGE_BYTES)  # fmt: skip
                    _damaged(len(MAGIC) <= offset and 0 <= length and offset + length <= end)
                    self.pages[name].append(Page(start, rows, offset, length, size, how, zipped, crc, low, high, other))  # fmt: skip
                    start += rows
                _damaged(start == self.rows)
        except (KeyError, TypeError, ValueError, AttributeError) as error:
            raise ValueError(f"the footer is damaged ({error})") from None
        if self.rows > max_rows:
            raise ValueError(f"the table has {self.rows} rows, more than max_rows")

    def close(self) -> None:
        self.file.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def page(self, name: str, i: int) -> np.ndarray:
        """The values of one page, checked against their hash."""
        p = self.pages[name][i]
        self.file.seek(p.offset)
        stored = self.file.read(p.length)
        self.bytes_read += p.length
        _damaged(zlib.crc32(stored) == p.crc, f"page {i} of {name}")
        payload = stored
        if p.zipped:
            unpacker = zlib.decompressobj()
            try:
                payload = unpacker.decompress(stored, p.size)
            except zlib.error:
                payload = b""
            _damaged(len(payload) == p.size and unpacker.eof and not unpacker.unconsumed_tail, f"page {i} of {name}")  # fmt: skip
        cursor = _Cursor(payload)
        values = WAYS[self.kinds[name]][p.how][1](cursor, p.rows)
        cursor.end()
        _damaged(len(values) == p.rows, f"page {i} of {name}")
        return values

    def read(self, columns: Iterable[str] | None = None, where: Iterable[tuple[str, str, Any]] = ()) -> dict[str, np.ndarray]:  # fmt: skip
        """Columns of the rows for which every test in `where` holds, such as ("price", "<", 10). Pages whose
        smallest and largest values rule out an answer are not read. None and NaN never pass a test, except
        NaN for "!="."""
        names = list(self.kinds) if columns is None else list(columns)
        tests = list(where)
        for name in names + [t[0] for t in tests]:
            if name not in self.kinds:
                raise KeyError(f"there is no column {name!r}")
        for _, op, _ in tests:
            if op not in OPS:
                raise ValueError(f"unknown test {op!r}, use one of {' '.join(OPS)}")
        ranges = [(0, self.rows)]
        for name, op, value in tests:
            allowed = [(p.start, p.start + p.rows) for p in self.pages[name] if _may(p, op, value)]
            ranges = _intersect(ranges, allowed)
        chosen = (
            np.concatenate([np.arange(a, b) for a, b in ranges]) if ranges else np.zeros(0, int)
        )
        cache: dict[tuple[str, int], np.ndarray] = {}
        for name, op, value in tests:
            chosen = chosen[_test(self.kinds[name], self._gather(name, chosen, cache), op, value)]
        return {name: self._gather(name, chosen, cache) for name in names}

    def _gather(self, name: str, rows: np.ndarray, cache: dict[tuple[str, int], np.ndarray]) -> np.ndarray:  # fmt: skip
        kind = self.kinds[name]
        out = np.empty(len(rows), dtype={"int": np.int64, "float": np.float64, "bool": bool, "str": object}[kind])  # fmt: skip
        for i, p in enumerate(self.pages[name]):
            a, b = np.searchsorted(rows, [p.start, p.start + p.rows])
            if b > a:
                if (name, i) not in cache:
                    cache[name, i] = self.page(name, i)
                out[a:b] = cache[name, i][rows[a:b] - p.start]
        return out


def _may(p: Page, op: str, value: Any) -> bool:
    """Whether a page can hold a row that passes the test, as far as its smallest and largest values tell."""
    low, high = p.low, p.high
    if op == "!=":
        return not (p.other == 0 and low is not None and low == high == value)
    if low is None and op in ("==", "<", "<="):
        return p.other < p.rows
    if op == "==":
        return low <= value and (high is None or value <= high)
    if op in ("<", "<="):
        return OPS[op](low, value)
    return high is None or OPS[op](high, value)


def _intersect(
    ranges: list[tuple[int, int]], allowed: list[tuple[int, int]]
) -> list[tuple[int, int]]:
    result, i, j = [], 0, 0
    while i < len(ranges) and j < len(allowed):
        a, b = max(ranges[i][0], allowed[j][0]), min(ranges[i][1], allowed[j][1])
        if a < b:
            if result and result[-1][1] == a:
                result[-1] = (result[-1][0], b)
            else:
                result.append((a, b))
        if ranges[i][1] < allowed[j][1]:
            i += 1
        else:
            j += 1
    return result


def _test(kind: str, values: np.ndarray, op: str, value: Any) -> np.ndarray:
    if kind == "str":
        if not isinstance(value, str):
            raise TypeError("texts can only be compared with texts")
        return np.array([v is not None and OPS[op](v, value) for v in values], dtype=bool)
    if isinstance(value, (str, bytes)) or value is None:
        raise TypeError("numbers can only be compared with numbers")
    if kind == "float" and isinstance(value, float) and math.isnan(value):
        return np.full(len(values), op == "!=")
    return np.asarray(OPS[op](values, value), dtype=bool)


def read(path: str | os.PathLike, columns: Iterable[str] | None = None, where: Iterable[tuple[str, str, Any]] = ()) -> dict[str, np.ndarray]:  # fmt: skip
    """Opens a file, reads what is asked for, and closes it again."""
    with Table(path) as table:
        return table.read(columns, where)
