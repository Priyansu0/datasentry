# File checks

Datasets with hundreds of files often have problems you cannot see from one file: a recording or download that was cut off, frames that went missing, an error page saved under a data file name, or names that sort in the wrong order. None of these raises an error until training fails, or quietly learns from the wrong data. DataSentry checks for them when you inspect a zip archive or a folder:

```bash
datasentry inspect captures.zip
datasentry inspect ./captures
```

This works for any kind of file. Tables and images also get their usual checks. A folder of other files, such as radar or sensor captures (`.bin`), NumPy arrays (`.npy`), audio (`.wav`) or HDF5 files, gets a files report: how many files of each type, their sizes, and the checks below. In the [web app](https://priyansu0.github.io/datasentry/app/), drop in the `.zip` (up to 1 GB).

No model is trained and nothing about your format needs to be configured. DataSentry reads how the file names are built and compares each file with its own repeat recordings and with the rest of its folder. A zip of files is read in place, without unpacking it, so a 1 GB archive is checked in a few seconds on a laptop and in the browser.

Figures and summaries in folders such as `results/`, `figures/` or `plots/` next to the recordings are left out (the report says so), so they do not turn a folder of captures into an image dataset.

## What is checked

- **Exact sizes.** When most files of a type in a folder have exactly the same size, as fixed-length captures, arrays of one shape and uncompressed clips do, every file of another size is reported with its size and the usual one. A cut-off file is the most common cause. Tables are left out because their size depends on their content.
- **Unusual sizes.** Otherwise, files are compared with others of the same type in the same folder, and only clear outliers are flagged: at least 4 times smaller or larger than the typical file and far outside the normal spread. The last part of a numbered table export may be shorter.
- **Empty files.** Files of 0 bytes.
- **Content and extension.** The first bytes of each file are compared with its extension: a `.npy` that is really an HTML error page, a `.jpg` that holds a PNG, binary data in a `.csv` or `.json`. Files without a fixed format, such as `.bin` and `.dat`, are only flagged when they hold a web page (a failed download); MATLAB, BMP and MP3 files only when they hold another known format.
- **Stray file types.** A `.docx` among 500 `.bin` files. README and LICENSE files are ignored.
- **Missing partners.** When most items come as a set of files with the same name, such as `12.bin` with `12.json`, or `images/12.jpg` with `labels/12.txt`, items that lack one are listed.
- **Numbering.** Missing numbers, and the same number used twice (`img_1` and `img_001`). Files that share a counter (`12.bin` and `12.json`) are checked together, so a gap means the number is missing from all of them. If one sequence is divided over train and test, or over class folders, it is checked as a whole. Dates, hashes and long IDs are not treated as counters.
- **Sorting.** Numbers without leading zeros, which put `img_10` before `img_2`.
- **Names.** Files that do not follow the pattern of the others, and leftover copies such as `photo (1).jpg`.
- **Readability.** Tables that cannot be opened. Damaged images are reported by the [image checks](images.md).
- **Clashing and awkward names.** Names that differ only in capital letters (one is lost when the data is unpacked on Windows or macOS), and commas, semicolons, quotes and similar characters that break shell commands and CSV file lists.

## How the names are read

Recordings are usually named after their settings, with a number for repeats: `F59.5 2Tx.bin`, `F59.5 2Tx (2).bin`, `F59.5 2Tx (3).bin`. DataSentry splits the names at spaces, underscores, commas and semicolons and finds the parts that vary together:

- **Settings never recorded.** When the names combine values in every possible way (here 15 values of the first part × `1Tx`/`2Tx`), a combination with no files is reported: `F64.45 2Tx: no files (the others have 3 recordings each)`.
- **Uneven repeats.** When most settings were recorded the same number of times, a setting with fewer or more is listed with the recordings it lacks: `N64 2Tx: 2 of 3 recordings (no 'N64 2Tx (2)')`.
- **Spelling.** A name part written differently in a few files, such as `1tx` among `1Tx`, which scripts that pick files by name treat as another setting.
- **Repeats are not copies.** When `(2)`, `(3)` … count up from the plain name across most settings, they are read as planned repeats, not as leftover copies.

Names that are identifiers (`cat_0001`, `dog_0042`) are not treated as settings, so ordinary image and table folders are not affected.

## Inside the files

Each file is read in sampled blocks (about 1 MB per file), so even large archives are checked quickly:

- **Identical files.** Two files with exactly the same bytes. Two real recordings are never byte-for-byte equal, so this is a copy; when the names say different settings (`F50 2Tx (3).bin = F80 2Tx.bin`), one of them was saved under the wrong name and its label is wrong (critical).
- **Blank files.** A file that is one byte value repeated, such as all zeros: right name, often right size, but nothing was recorded.
- **Zero padding.** A file that ends in a long run of zeros the others do not have, as when a recording stops early and is filled up to the expected size.
- **Unusual content.** Byte statistics (share of zero bytes, how varied the bytes are and, read as 16-bit numbers, the spread of the values and how many sit at the limit) are compared first with the other recordings of the same setting and then with the whole folder. One repeat that differs from its siblings, or a saturated receiver (`36.9% of values at the 16-bit limit`), is reported. When every recording of a setting differs in the same way, as an empty scene or the sensor switched off would, it is listed as information, not as damage.

Text files and compressed formats (zip, Parquet, MP3, …) are left out of the byte statistics, and images keep their own duplicate checks.

For example, a zip of radar captures (15 settings × `1Tx`/`2Tx` × 3 repeats) with typical mistakes:

```
✖  1 empty file                                      F65.5 2Tx (4).bin
✖  1 file with no data in it                         F100 1Tx (2).bin: every byte is 0x00
✖  2 files identical to another file                 F50 2Tx (3).bin = F80 2Tx.bin
✖  1 file whose content does not match the extension F80 1Tx (2).bin contains an HTML page
✖  2 files not the size of the others                N62 1Tx.bin: 1,500,000 bytes (others: 2,097,152 bytes, 71.5% of that)
▲  7 files with a name part spelled differently      '1tx' in 3 files, e.g. F10 1tx.bin (written '1Tx' in 42 other names)
▲  1 combination of name parts without files         F64.45 2Tx: no files (the others have 3 recordings each)
▲  1 file ending in a long run of zeros              N62 2Tx.bin: last 614.4 KB are zeros (30% of the file)
▲  2 settings with a different number of recordings  N64 2Tx: 2 of 3 recordings (no 'N64 2Tx (2)')
▲  1 file whose content differs from the rest        N69.5 1Tx (3).bin: … 36.9% of values at the 16-bit limit, which suggests saturation
●  4 names with characters that break scripts        1obj_12;24,at115cm/ (comma, semicolon)
```

And a folder of captures with a missing partner file and a gap in the numbering:

```
▲  2 files without the file that usually goes with it capture_018: no .json file (has .bin)
▲  1 number missing from numbered files              capture_#.bin/.json: 7 (numbers run from 1 to 21)
```

In Python, `report.files_profile` holds the file counts and sizes by type:

```python
report = datasentry.inspect("captures.zip")
report.kind                                 # "files"
report.files_profile.types[".bin"].files    # 20
```

## Require equal sizes

If every file should have nearly the same size, set the allowed ratio in `datasentry.toml`:

```toml
[thresholds]
file_size_ratio = 1.1   # within 1.1 times the typical size
```

Compressed formats such as JPEG and PNG vary in size with their content, so a strict ratio is best kept for fixed-length recordings, uncompressed images and equal-sized table parts.

## Fix the names

```bash
datasentry rename photos.zip --dry-run        # preview
datasentry rename photos.zip                  # writes photos-renamed.zip
datasentry rename ./photos -o ./clean -p "{split}_{folder}_{n}"
```

`cat/IMG 7.jpg` becomes `cat/cat_0001.jpg`, and so on in natural order (2 before 10). The pattern can use `{folder}`, `{split}` and `{n}`.

- The original is never changed, and existing files are never overwritten.
- Files with the same name stay together: `12.jpg` with `12.txt`, and files in parallel `images/`, `labels/`, `masks/` or `annotations/` folders.
- `train.csv`, `test.csv` and files unrelated to the data, such as a README, keep their names.
- `<output>.names.csv` lists every old and new name. If a file such as `labels.csv` mentions old names, DataSentry warns you; use this list to update it.

In Python:

```python
result = datasentry.rename("photos.zip", "photos-clean.zip")
result.renamed    # {"cat/IMG 7.jpg": "cat/cat_0001.jpg", ...}
result.warnings
```
