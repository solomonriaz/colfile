"""Writes made-up tables in several ways and reads parts of them. Writes results.json."""

import csv
import io
import json
import os
import sys
import tempfile
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import colfile
from colfile import Table, write

CITIES = ["Oslo", "Lima", "Pune", "Kyiv", "Quito", "Accra", "Hanoi", "Porto", "Cusco", "Dakar", "Lagos", "Perth", "Sucre", "Turin", "Bern", "Riga", "Baku", "Doha", "Kobe", "Nice", "Graz", "Lyon", "Gent", "Bonn", "Ulm", "Kiel", "Linz", "Brno", "Pecs", "Cork"]  # fmt: skip
WORDS = [
    "the",
    "of",
    "and",
    "to",
    "in",
    "a",
    "is",
    "was",
    "for",
    "on",
    "that",
    "with",
    "as",
    "by",
    "at",
    "from",
    "it",
    "an",
    "were",
    "are",
    "which",
    "this",
    "be",
    "or",
    "has",
    "had",
    "not",
    "but",
    "all",
    "new",
    "more",
    "one",
    "two",
    "can",
    "may",
    "will",
    "after",
    "first",
    "other",
    "some",
    "time",
    "would",
    "been",
    "its",
    "into",
    "only",
    "over",
    "such",
    "most",
    "when",
    "where",
    "about",
    "these",
    "there",
    "many",
    "then",
    "than",
    "them",
    "out",
    "under",
    "each",
    "year",
    "while",
    "city",
    "water",
    "house",
    "road",
    "train",
    "ship",
    "bread",
    "stone",
    "light",
    "river",
    "paper",
    "glass",
    "music",
    "field",
    "sound",
    "color",
    "north",
]
QUERY = "price and quantity in Lima, last 5% of the time"


def table(seed, n):
    rng = np.random.default_rng(seed)
    counts = rng.integers(3, 30, n)
    words = np.array(WORDS, dtype=object)[rng.integers(0, len(WORDS), counts.sum())]
    ends = np.cumsum(counts)
    notes = [" ".join(words[a:b]) for a, b in zip(ends - counts, ends)]
    for i in np.nonzero(rng.random(n) < 0.3)[0]:
        notes[i] = None
    return {
        "id": np.arange(n) + 1_000_000,
        "time": 1_700_000_000 + np.cumsum(rng.exponential(30, n)).astype(np.int64),
        "city": [CITIES[i] for i in (rng.zipf(1.3, n) - 1) % len(CITIES)],
        "product": [f"product {i}" for i in rng.integers(0, 2000, n)],
        "price": np.round(rng.lognormal(3, 1, n), 2),
        "quantity": rng.integers(1, 21, n),
        "rating": rng.normal(3.5, 1, n),
        "returned": rng.random(n) < 0.03,
        "note": notes,
    }


def as_csv(data):
    text = io.StringIO()
    out = csv.writer(text)
    out.writerow(list(data))
    out.writerows(zip(*[v.tolist() if isinstance(v, np.ndarray) else v for v in data.values()]))
    return text.getvalue().encode()


def size_of(data, choices=None, level=6, **options):
    old = dict(colfile.CHOICES)
    if choices:
        colfile.CHOICES.update(choices)
    try:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "t.col"
            begin = time.perf_counter()
            write(path, data, level=level, **options)
            seconds = time.perf_counter() - begin
            return os.path.getsize(path), seconds
    finally:
        colfile.CHOICES.clear()
        colfile.CHOICES.update(old)


def sizes(n):
    """The same table as CSV and as colfile."""
    data = table(0, n)
    text = as_csv(data)
    plain = {"int": ["plain"], "float": ["plain"], "str": ["plain"], "bool": ["bits"]}
    rows = {
        "CSV": len(text),
        "CSV, compressed": len(zlib.compress(text, 6)),
        "colfile, plain values, not compressed": size_of(data, plain, level=0)[0],
        "colfile, plain values, compressed": size_of(data, plain)[0],
        "colfile": size_of(data)[0],
    }
    return {name: round(size / 1e6, 1) for name, size in rows.items()}


def questions(n):
    """How much of the file three questions read, and how long they take. Runs alone, for the times."""
    data = table(0, n)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "t.col"
        begin = time.perf_counter()
        write(path, data)
        result = {"rows": n, "seconds to write": round(time.perf_counter() - begin, 2)}
        size = os.path.getsize(path)
        late = int(np.quantile(data["time"], 0.95))
        asks = {
            "the whole table": (None, []),
            "one column (price)": (["price"], []),
            QUERY: (["price", "quantity"], [("city", "==", "Lima"), ("time", ">=", late)]),
            "the note of one id": (["note"], [("id", "==", 1_000_000 + n // 3)]),
            "prices above 1,000": (["id", "price"], [("price", ">", 1000)]),
            "prices in Ulm, at any time": (["price"], [("city", "==", "Ulm")]),
        }
        for name, (columns, where) in asks.items():
            begin = time.perf_counter()
            with Table(path) as t:
                found = t.read(columns, where)
                read = t.bytes_read
            seconds = time.perf_counter() - begin
            rows = len(next(iter(found.values())))
            result[name] = {"rows": rows, "% of the file": round(100 * read / size, 2), "seconds": round(seconds, 3)}  # fmt: skip
        text = as_csv(data)
        begin = time.perf_counter()
        hits = sum(1 for row in csv.DictReader(io.StringIO(text.decode())) if row["city"] == "Lima" and int(row["time"]) >= late)  # fmt: skip
        result["the same with CSV"] = {"rows": hits, "% of the file": 100, "seconds": round(time.perf_counter() - begin, 3)}  # fmt: skip
    return result


def targets(target):
    """Bigger pages: a smaller file, but more to read for a question."""
    data = table(0, 1_000_000)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "t.col"
        write(path, data, target=target)
        size = os.path.getsize(path)
        late = int(np.quantile(data["time"], 0.95))
        with Table(path) as t:
            pages = sum(len(p) for p in t.pages.values())
            t.read(["price", "quantity"], [("city", "==", "Lima"), ("time", ">=", late)])
            read = t.bytes_read
    return {"MB": round(size / 1e6, 2), "pages": pages, "% read for the question": round(100 * read / size, 2)}  # fmt: skip


def edited(data, change, rng):
    n = len(data["id"])
    more = table(int(rng.integers(10**6)), 10_000)

    def join(parts):
        return {k: np.concatenate([np.asarray(p[k], dtype=object if k in ("city", "product", "note") else None) for p in parts]) for k in data}  # fmt: skip

    def part(d, a, b):
        return {k: v[a:b] for k, v in d.items()}

    if change == "3,000 rows inserted at two places":
        return join([part(data, 0, 10_000), part(more, 0, 1000), part(data, 10_000, 50_000), part(more, 1000, 3000), part(data, 50_000, n)])  # fmt: skip
    if change == "4,000 rows deleted at two places":
        return join([part(data, 0, 10_000), part(data, 11_000, 50_000), part(data, 53_000, n)])
    if change == "10,000 rows added at the end":
        return join([data, more])
    new = {
        k: np.array(v, dtype=object) if isinstance(v, list) else v.copy() for k, v in data.items()
    }
    rows = rng.choice(n, 100, replace=False)
    new["price"][rows] = np.round(new["price"][rows] * 1.1, 2)
    return new


CHANGES = ["3,000 rows inserted at two places", "4,000 rows deleted at two places", "10,000 rows added at the end", "100 prices changed"]  # fmt: skip


def versions(job):
    """Pages of the new file that are not in the old one. A store that keeps whole pages only stores these."""
    change, by_content, seed, target = job
    rng = np.random.default_rng(seed)
    data = {k: np.array(v, dtype=object) if isinstance(v, list) else v for k, v in table(seed, 100_000).items()}  # fmt: skip
    new = edited(data, change, rng)
    with tempfile.TemporaryDirectory() as folder:
        found = []
        for name, d in (("old", data), ("new", new)):
            path = Path(folder) / f"{name}.col"
            write(path, {k: list(v) if v.dtype == object else v for k, v in d.items()}, target, by_content)  # fmt: skip
            with Table(path) as t:
                found.append(
                    {(p.crc, p.length): p.length for pages in t.pages.values() for p in pages}
                )
            size = os.path.getsize(path)
    old, now = found
    fresh = size - sum(length for key, length in now.items() if key in old)
    return {"MB": round(size / 1e6, 2), "MB new": round(fresh / 1e6, 2)}


def main():
    results = {"questions": questions(1_000_000)}
    seeds = [1, 2] if "--unseen" in sys.argv else [1]
    ways = {"fixed pages": (False, 4096), "pages by content": (True, 4096), "pages by content, 1,024 rows": (True, 1024)}  # fmt: skip
    jobs = [(change, by_content, seed, target) for seed in seeds for change in CHANGES for by_content, target in ways.values()]  # fmt: skip
    with ProcessPoolExecutor(6) as pool:
        sized = pool.submit(sizes, 1_000_000)
        pages = dict(zip([1024, 4096, 16384], pool.map(targets, [1024, 4096, 16384])))
        found = dict(zip(jobs, pool.map(versions, jobs)))
        results["sizes"] = sized.result()
    results["targets"] = pages
    results["versions"] = {
        f"{change} (seed {seed})" if len(seeds) > 1 else change: {
            name: found[change, by_content, seed, target]
            for name, (by_content, target) in ways.items()
        }
        for seed in seeds
        for change in CHANGES
    }
    if len(seeds) == 1:
        Path("results.json").write_text(json.dumps(results, indent=1))
    json.dump(results, sys.stdout, indent=1)


if __name__ == "__main__":
    main()
