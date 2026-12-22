import json
import os
import struct
import zlib

import numpy as np
import pytest

import colfile
from colfile import MAGIC, MAX_PAGE_ROWS, WAYS, Table, _Cursor, read, write

WORDS = ["Oslo", "Lima", "Pune", "Kyiv", "Quito", "Accra", "ß", "語", "🙂", "\ud800", "", "a" * 70]


def column(rng, kind, style, n):
    """Values of one type, in a shape that suits a certain way of storing them."""
    if kind == "int":
        return {
            "random": rng.integers(-(2**63), 2**63 - 1, n, dtype=np.int64, endpoint=True),
            "sorted": np.cumsum(rng.integers(0, 50, n)) - 10**6,
            "few": rng.choice([-7, 0, 3, 2**62], n),
            "runs": np.repeat(rng.integers(0, 9, n), rng.integers(1, 40, n))[:n],
            "edges": rng.choice([-(2**63), 2**63 - 1, 0, -1], n),
            "signs": rng.choice([-1, 1], n),
        }[style].astype(np.int64)
    if kind == "float":
        return {
            "random": rng.normal(size=n) * 10.0 ** rng.integers(-300, 300, n),
            "sorted": np.cumsum(rng.random(n)),
            "few": rng.choice([0.5, -2.25, 1e300], n),
            "runs": np.repeat(np.round(rng.normal(size=n), 2), rng.integers(1, 40, n))[:n],
            "edges": rng.choice([np.nan, np.inf, -np.inf, -0.0, 0.0, 5e-324, 0.1], n),
            "signs": rng.choice([-0.0, 0.25, -1.5], n),
        }[style]
    if kind == "bool":
        return {
            "random": rng.random(n) < 0.5,
            "sorted": np.arange(n) > n // 3,
            "few": rng.random(n) < 0.02,
            "runs": np.repeat(rng.random(n) < 0.5, rng.integers(1, 40, n))[:n],
            "edges": np.ones(n, bool),
            "signs": rng.random(n) < 0.9,
        }[style]
    words = {
        "random": [WORDS[i] for i in rng.integers(0, len(WORDS), n)],
        "sorted": sorted(f"name {i:05}" for i in rng.integers(0, 3000, n)),
        "few": [["x", None][i] for i in rng.integers(0, 2, n)],
        "runs": [WORDS[i] for i in np.repeat(rng.integers(0, 6, n), rng.integers(1, 40, n))[:n]],
        "edges": [None] * n,
        "signs": ["-0", "0", None][0:1] * n,
    }[style]
    return words


KINDS = ["int", "float", "bool", "str"]
STYLES = ["random", "sorted", "few", "runs", "edges", "signs"]


def same(a, b):
    """The same values of the same type, floats compared bit by bit."""
    b = np.asarray(b)
    if b.dtype == np.float64:
        return np.array_equal(np.asarray(a, dtype=np.float64).view(np.uint64), b.view(np.uint64))
    if b.dtype != object:
        return np.asarray(a).dtype == b.dtype and np.asarray(a).tolist() == b.tolist()
    a = list(a)
    return len(a) == len(b) and all(x == y and type(x) is type(y) for x, y in zip(a, b.tolist()))


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("style", STYLES)
def test_every_way_gives_back_every_value(kind, style):
    rng = np.random.default_rng(len(kind) * 10 + STYLES.index(style))
    for n in (1, 2, 17, 1000):
        values = colfile._kind(column(rng, kind, style, n))[1]
        for how, (encode, decode) in WAYS[kind].items():
            if how in ("delta", "runs") and n < 2:
                continue
            payload = encode(values)
            if payload is None:
                assert how == "decimal"
                continue
            cursor = _Cursor(payload)
            assert same(values, decode(cursor, n)), how
            cursor.end()


@pytest.mark.parametrize("seed", range(4))
def test_files(tmp_path, seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(1, 5000))
    table = {f"{kind} {style}": column(rng, kind, style, n) for kind in KINDS for style in STYLES}
    path = tmp_path / "t.col"
    write(path, table, target=int(rng.choice([16, 64, 4096])), by_content=bool(seed % 2))
    found = read(path)
    assert list(found) == list(table)
    for name, values in table.items():
        assert same(values, found[name]), name
    assert not (tmp_path / "t.col.part").exists()


def test_small_tables(tmp_path):
    write(tmp_path / "empty.col", {})
    assert read(tmp_path / "empty.col") == {}
    write(tmp_path / "none.col", {"a": [], "b": np.zeros(0)})
    assert {k: len(v) for k, v in read(tmp_path / "none.col").items()} == {"a": 0, "b": 0}
    write(tmp_path / "one.col", {"a": [5], "b": ["x"], "c": [True], "d": [2.5]})
    assert {k: v.tolist() for k, v in read(tmp_path / "one.col").items()} == {"a": [5], "b": ["x"], "c": [True], "d": [2.5]}  # fmt: skip


def brute(table, tests):
    keep = np.ones(len(next(iter(table.values()))), bool)
    for name, op, value in tests:
        values = table[name]
        keep &= [v is not None and colfile.OPS[op](v, value) for v in values]
    return keep


@pytest.mark.parametrize("seed", range(8))
def test_tests_against_reading_everything(tmp_path, seed):
    rng = np.random.default_rng(100 + seed)
    n = 3000
    table = {
        "id": np.arange(n),
        "time": np.cumsum(rng.integers(0, 9, n)),
        "price": np.round(rng.uniform(0, 50, n), 2),
        "noise": np.where(rng.random(n) < 0.05, np.nan, rng.normal(size=n)),
        "city": column(rng, "str", "random", n),
        "tag": column(rng, "str", "sorted", n),
        "flag": column(rng, "bool", "runs", n),
    }
    path = tmp_path / "t.col"
    write(path, table, target=16)
    with Table(path) as t:
        everything = sum(p.length for pages in t.pages.values() for p in pages)
        for _ in range(60):
            tests = []
            for _ in range(int(rng.integers(1, 4))):
                name = str(rng.choice(list(table)))
                op = str(rng.choice(list(colfile.OPS)))
                pick = table[name][int(rng.integers(0, n))]
                value = pick if pick is not None else "Oslo"
                if name in ("id", "time") and rng.random() < 0.3:
                    value = int(rng.integers(-100, 30_000))
                tests.append((name, op, value))
            keep = brute(table, tests)
            got = t.read(["id", "city", "noise"], where=tests)
            assert got["id"].tolist() == np.nonzero(keep)[0].tolist(), tests
            assert same([table["city"][i] for i in np.nonzero(keep)[0]], got["city"])
            assert same(table["noise"][keep], got["noise"])
        assert t.bytes_read < 60 * everything


def test_a_range_of_a_sorted_column_reads_little(tmp_path):
    n = 200_000
    rng = np.random.default_rng(5)
    write(tmp_path / "t.col", {"time": np.cumsum(rng.integers(1, 5, n)), "price": rng.random(n)})
    with Table(tmp_path / "t.col") as t:
        size = os.path.getsize(tmp_path / "t.col")
        start = int(t.read(["time"])["time"][n // 2])
        before = t.bytes_read
        found = t.read(["price"], where=[("time", ">=", start), ("time", "<", start + 1000)])
        assert 200 < len(found["price"]) < 1000
        assert t.bytes_read - before < size / 20


def pages(path):
    with Table(path) as t:
        return {(p.crc, p.length): p.length for name in t.pages for p in t.pages[name]}


@pytest.mark.parametrize("by_content", [True, False])
def test_inserted_rows_change_few_pages(tmp_path, by_content):
    rng = np.random.default_rng(7)

    def rows(n):
        return {"id": rng.integers(0, 10**9, n), "word": column(rng, "str", "random", n), "price": np.round(rng.uniform(0, 9, n), 2)}  # fmt: skip

    old = rows(20_000)
    new = {k: list(v[:2000]) + list(m) + list(v[2000:10_000]) + list(m2) + list(v[10_000:]) for (k, v), m, m2 in zip(old.items(), rows(200).values(), rows(400).values())}  # fmt: skip
    new = {k: np.array(v) if k != "word" else v for k, v in new.items()}
    write(tmp_path / "old.col", old, target=256, by_content=by_content)
    write(tmp_path / "new.col", new, target=256, by_content=by_content)
    before, after = pages(tmp_path / "old.col"), pages(tmp_path / "new.col")
    fresh = sum(size for key, size in after.items() if key not in before) / sum(after.values())
    assert fresh < 0.15 if by_content else fresh > 0.6


def test_sizes_of_pages():
    rng = np.random.default_rng(3)
    for target in (16, 256, 4096):
        hashes = colfile._hashes("int", rng.integers(0, 10**9, 300_000))
        ends = colfile._ends(hashes, target, True)
        sizes = np.diff([0, *ends])
        assert ends[-1] == 300_000
        assert sizes[:-1].min() >= target // 4 and sizes.max() <= 4 * target
        assert 0.6 * target < sizes.mean() < 1.6 * target


def footer_parts(path):
    data = path.read_bytes()
    length, _ = struct.unpack("<QI", data[-16:-4])
    end = len(data) - 16 - length
    return data[:end], json.loads(data[end:-16])


def with_footer(path, head, footer):
    text = json.dumps(footer).encode()
    path.write_bytes(head + text + struct.pack("<QI", len(text), zlib.crc32(text)) + MAGIC)


def test_every_damaged_byte_is_noticed(tmp_path):
    rng = np.random.default_rng(11)
    path = tmp_path / "t.col"
    write(path, {"a": np.arange(300), "b": column(rng, "str", "random", 300)}, target=64)
    good = path.read_bytes()
    for i in range(len(good)):
        bad = bytearray(good)
        bad[i] ^= 1 << int(rng.integers(0, 8))
        path.write_bytes(bytes(bad))
        with pytest.raises(ValueError):
            read(path)
    for size in range(0, len(good), 7):
        path.write_bytes(good[:size])
        with pytest.raises(ValueError):
            read(path)


def test_footers_that_lie(tmp_path):
    path = tmp_path / "t.col"
    write(path, {"a": np.arange(100), "b": ["x"] * 100})
    head, footer = footer_parts(path)

    def change(edit, error=ValueError, **options):
        lie = json.loads(json.dumps(footer))
        edit(lie)
        with_footer(path, head, lie)
        with pytest.raises(error):
            Table(path, **options).read()

    change(lambda f: f["columns"][0]["pages"][0].__setitem__(0, MAX_PAGE_ROWS + 1))
    change(lambda f: f["columns"][0]["pages"][0].__setitem__(3, 1 << 40))
    change(lambda f: f["columns"][0]["pages"][0].__setitem__(1, 10**9))
    change(lambda f: f["columns"][0]["pages"][0].__setitem__(4, "pickle"))
    change(lambda f: f.__setitem__("rows", 10**12))
    change(lambda f: f["columns"].append(f["columns"][0]))
    change(lambda f: f["columns"][1].__setitem__("kind", "int"))
    change(lambda f: f.__setitem__("columns", "x"))
    change(lambda f: None, max_rows=99)
    # A page that unpacks into more than it says.
    page = footer["columns"][0]["pages"][0]
    change(lambda f: f["columns"][0]["pages"][0].__setitem__(3, page[3] - 1))


def test_random_pages_are_refused_or_read():
    """Bytes of a page that are not what a writer wrote, as if the hash had not noticed."""
    rng = np.random.default_rng(13)
    for _ in range(4000):
        kind = str(rng.choice(KINDS))
        how = str(rng.choice(list(WAYS[kind])))
        n = int(rng.integers(1, 300))
        data = rng.bytes(int(rng.integers(0, 120)))
        if rng.random() < 0.5:  # Mostly right sizes, so that the reading gets far.
            data = struct.pack("<Q", int(rng.integers(0, n + 2))) + bytes([int(rng.integers(0, 12))]) + data  # fmt: skip
        try:
            cursor = _Cursor(data)
            values = WAYS[kind][how][1](cursor, n)
        except ValueError:
            continue
        assert len(values) == n


def test_writing_is_all_or_nothing(tmp_path, monkeypatch):
    path = tmp_path / "t.col"
    write(path, {"a": [1, 2, 3]})
    good = path.read_bytes()
    calls = []

    def broken(kind, values):
        calls.append(1)
        if len(calls) == 3:
            raise OSError("the disk is full")
        return 0, 0, 0

    monkeypatch.setattr(colfile, "_statistics", broken)
    with pytest.raises(OSError, match="full"):
        write(path, {"a": np.arange(1000), "b": np.arange(1000.0)}, target=64)
    assert path.read_bytes() == good
    assert not (tmp_path / "t.col.part").exists()


def test_mistakes(tmp_path):
    path = tmp_path / "t.col"
    with pytest.raises(ValueError, match="same number"):
        write(path, {"a": [1, 2], "b": [1]})
    with pytest.raises(TypeError):
        write(path, {"a": [1, None]})
    with pytest.raises(TypeError):
        write(path, {"a": [b"x"]})
    with pytest.raises(TypeError):
        write(path, {"a": np.array([2**64 - 1], dtype=np.uint64)})
    with pytest.raises(ValueError, match="power of two"):
        write(path, {"a": [1]}, target=100)
    write(path, {"a": [1, 2], "b": ["x", "y"]})
    with pytest.raises(KeyError):
        read(path, ["c"])
    with pytest.raises(ValueError, match="unknown test"):
        read(path, where=[("a", "=", 1)])
    with pytest.raises(TypeError):
        read(path, where=[("b", "<", 3)])
    with pytest.raises(TypeError):
        read(path, where=[("a", "<", "3")])


def test_the_way_fits_the_values(tmp_path):
    rng = np.random.default_rng(17)
    n = 20_000
    table = {
        "id": np.arange(n) * 7 + 10**12,
        "price": np.round(rng.lognormal(3, 1, n), 2),
        "rating": rng.normal(size=n),
        "city": [["Oslo", "Lima", "Pune"][i] for i in rng.integers(0, 3, n)],
        "tag": sorted(f"tag {i}" for i in rng.integers(0, 30, n)),
        "ok": rng.random(n) < 0.5,
    }
    write(tmp_path / "t.col", table)
    with Table(tmp_path / "t.col") as t:
        ways = {name: {p.how for p in pages} for name, pages in t.pages.items()}
    assert ways["id"] == {"delta"} and ways["price"] == {"decimal"} and ways["city"] == {"dict"}
    assert (
        ways["tag"] == {"runs"} and ways["ok"] == {"bits"} and ways["rating"] <= {"plain", "split"}
    )
