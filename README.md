# colfile

[![tests](https://github.com/solomonriaz/colfile/actions/workflows/tests.yml/badge.svg)](https://github.com/solomonriaz/colfile/actions/workflows/tests.yml)

A file format for tables that lets you read only the parts you need. In a table of a million sales, the prices in one city during the last 5% of the time come from 1.17% of the file, in 0.013 seconds. CSV has to be read whole for this, which takes 1.228 seconds. And when 3,000 rows are inserted at two places, 20% of the file is new. A store that keeps versions finds the rest again.

```python
import os

import numpy as np

from colfile import Table, write

rng = np.random.default_rng(0)
n = 100_000
write(
    "sales.col",
    {
        "time": np.cumsum(rng.integers(1, 60, n)),
        "city": rng.choice(["Oslo", "Lima", "Pune"], n).tolist(),
        "price": np.round(rng.lognormal(3, 1, n), 2),
    },
)
with Table("sales.col") as table:
    found = table.read(["price"], where=[("city", "==", "Lima"), ("time", ">=", 2_900_000)])
    print(len(found["price"]), found["price"][:3])
    print(table.bytes_read, "of", os.path.getsize("sales.col"), "bytes read")
    print({name: pages[0].how for name, pages in table.pages.items()})
```

```
1069 [64.11 52.35 12.43]
23363 of 303582 bytes read
{'time': 'delta', 'city': 'dict', 'price': 'decimal'}
```

The times grow, so they are stored as differences. There are only three cities, so each one is stored once. The prices have two decimals, so they are stored as whole cents.

## Inspired by Hugging Face

Hugging Face keeps its datasets as Parquet files, and its storage finds the parts of a file that it already has. A Parquet writer usually ends a page when the page reaches a certain size, so one inserted row moves the ends of all later pages. [Parquet Content-Defined Chunking](https://huggingface.co/blog/parquet-cdc) (Krisztian Szucs, 2025) lets the values decide where the pages end. In one of its experiments, 3,000 rows were inserted into 100,000 at two places. Without the option 89.8 MB had to be uploaded, and with it 6.00 MB. I wanted to see how pages by content fit together with the other parts of a column format: the encodings, the statistics and the skipping. This is an independent project. It is not affiliated with Hugging Face or with Apache Parquet.

## How it works

- **Columns and pages.** Each column is stored on its own and cut into pages of about 4,096 rows. The end of the file holds a list of all pages: where they are, how they are stored, a checksum, and their smallest and largest value.
- **Skipping.** For a test such as `("time", ">=", t)`, a page whose largest time is below `t` cannot hold an answer and is not read. The rows that remain are tested exactly. Then only those pages of the other columns are read that hold these rows.
- **Pages by content.** Each value gets a 64-bit hash. A page can end after a value when the hashes of the last 16 values, rotated and combined, start with enough zero bits. Before 4,096 rows an end needs more zero bits, and after it fewer. No page has less than a quarter of the rows or more than four times as many. This is how [FastCDC](https://www.usenix.org/conference/atc16/technical-sessions/presentation/xia) cuts bytes, used on values. After an inserted row, the ends soon fall on the same values as before, and the pages after it are the same bytes as before.
- **Ways to store a page.** Each page tries every way for its type and keeps the one that compresses best with zlib.
  - Numbers: as they are, as differences to the number before, as distances from the smallest, as a dictionary, or as runs.
  - Floats: as they are, split into their eight bytes, as a dictionary, or as whole numbers and a power of ten. The last one is only used if every bit comes back.
  - Texts: one after the other, as a dictionary, or as runs of the dictionary.
  - Booleans: as bits, or as runs.

  Numbers inside these ways take as many bits as the largest of them needs.
- **Damage.** Every page and the list at the end have a CRC-32. A page is unpacked only up to the size that the list promises, and every count in it is checked against the bytes that are really there. A file that claims more than `max_rows` rows (100 million by default) is refused: like a zip bomb, a small file can claim a huge table. The tests change one bit in every byte of a file, one byte at a time, and cut the file at many lengths. Each time `read` raises ValueError.
- **Writing** goes into a file with another name first, and replaces the old file only when it is complete.

## Results

From `results.json`, written by `python benchmark.py` (about 50 seconds). The table has a million made-up sales with an id, a time, a city, a product, a price, a quantity, a rating, a flag for returns, and a note of a few words that is empty in 30% of the rows.

**Size:**

| Format | MB |
| --- | --- |
| CSV | 124.0 |
| CSV, compressed with zlib | 43.2 |
| colfile, values as they are, not compressed | 110.7 |
| colfile, values as they are, compressed | 34.8 |
| colfile | 30.1 |

**Questions**, with pages of 4,096 rows:

| Question | Rows | % of the file read | Seconds |
| --- | --- | --- | --- |
| the whole table | 1,000,000 | 100.0 | 0.447 |
| one column (price) | 1,000,000 | 6.87 | 0.05 |
| price and quantity in Lima, last 5% of the time | 5,827 | 1.17 | 0.013 |
| the note of one id | 1 | 0.7 | 0.004 |
| prices above 1,000 | 42 | 1.83 | 0.009 |
| prices in Ulm, at any time | 13,096 | 8.96 | 0.094 |
| the third one, with CSV | 5,827 | 100 | 1.228 |

Writing the table takes 8.26 seconds.

**Edits.** A table of 100,000 sales, changed in four ways. The share of the new file whose pages are not in the old one, the list at the end included. That is all a store of versions has to keep:

| Change | Pages of 4,096 rows | Pages by content | By content, 1,024 rows |
| --- | --- | --- | --- |
| 3,000 rows inserted at two places | 92% | 20% | 11% |
| 4,000 rows deleted at two places | 91% | 24% | 6% |
| 10,000 rows added at the end | 11% | 11% | 11% |
| 100 prices changed | 7% | 7% | 6% |

I ran these edits once more at the end, on a second table. With pages by content, the insertions made 14% of the file new and the deletions 15%. These numbers count whole pages that are found again. Hugging Face's storage cuts the bytes of a file into chunks, so its numbers measure something else.

**Size of the pages:**

| Rows per page | MB | Pages | % read for the question about Lima |
| --- | --- | --- | --- |
| 1,024 | 31.87 | 7,098 | 2.39 |
| 4,096 | 30.11 | 1,784 | 1.17 |
| 16,384 | 28.68 | 452 | 1.04 |

## Where it fails

- **Unsorted columns.** The smallest and largest values only help when the values of a page are close together. Ulm comes up in every page, so the prices in Ulm need the whole column of cities and every page of prices: 8.96% of the file.
- **Every edit costs a page in every column.** An inserted row lands in one page of each column, and that page is new. With pages of 4,096 rows, two insertions into 100,000 rows make 20% of the file new. Pages of 1,024 rows bring this down to 11%, and make the file 5.8% larger.
- **Changes everywhere.** 100 changed prices touch almost every page of prices, so the whole column is new, with pages by content or without.
- **Rows added at the end** gain nothing from pages by content. Only the last page of each column changes either way.
- **Writing is slow.** Every page tries every way and compresses each of them.

## Run it

```
git clone https://github.com/solomonriaz/colfile
cd colfile
pip install -e ".[dev]"
pytest
python benchmark.py
```

## Limitations

- The whole table is in memory while it is written, and so is everything that a question returns.
- Numbers, floats, booleans and texts. No dates (store them as numbers) and no nested values. Only texts can be None.
- The tests of a question are combined with "and". There is no "or".
- A text longer than 64 characters is not kept as the largest value of a page, so such pages are always read for `>` and `>=`.
- Compression is zlib only.

## License

MIT, for the code in this repository.
