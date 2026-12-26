# File checks

Datasets with hundreds of files often have problems you cannot see from one file: a recording or download that was cut off, frames that went missing, an error page saved under a data file name, or names that sort in the wrong order. None of these raises an error until training fails, or quietly learns from the wrong data. DataSentry checks for them when you inspect a zip archive or a folder:

```bash
datasentry inspect captures.zip
datasentry inspect ./captures
```

This works for any kind of file. Tables and images also get their usual checks. A folder of other files, such as radar or sensor captures (`.bin`), NumPy arrays (`.npy`), audio (`.wav`) or HDF5 files, gets a files report: how many files of each type, their sizes, and the checks below. In the [web app](https://priyansu0.github.io/datasentry/app/), drop in the `.zip`.

## What is checked

- **Exact sizes.** When most files of a type in a folder have exactly the same size, as fixed-length captures, arrays of one shape and uncompressed clips do, every file of another size is reported with its size and the usual one. A cut-off file is the most common cause. Tables are left out because their size depends on their content.
- **Unusual sizes.** Otherwise, files are compared with others of the same type in the same folder, and only clear outliers are flagged: at least 4 times smaller or larger than the typical file and far outside the normal spread. The last part of a numbered table export may be shorter.
- **Empty files.** Files of 0 bytes.
- **Content and extension.** The first bytes of each file are compared with its extension: a `.npy` that is really an HTML error page, a `.jpg` that holds a PNG, binary data in a `.csv` or `.json`. Files without a fixed format, such as `.bin` and `.dat`, are not checked this way; MATLAB, BMP and MP3 files are only flagged when they hold another known format.
- **Stray file types.** A `.docx` among 500 `.bin` files. README and LICENSE files are ignored.
- **Missing partners.** When most items come as a set of files with the same name, such as `12.bin` with `12.json`, or `images/12.jpg` with `labels/12.txt`, items that lack one are listed.
- **Numbering.** Missing numbers, and the same number used twice (`img_1` and `img_001`). Files that share a counter (`12.bin` and `12.json`) are checked together, so a gap means the number is missing from all of them. If one sequence is divided over train and test, or over class folders, it is checked as a whole. Dates, hashes and long IDs are not treated as counters.
- **Sorting.** Numbers without leading zeros, which put `img_10` before `img_2`.
- **Names.** Files that do not follow the pattern of the others, and leftover copies such as `photo (1).jpg`.
- **Readability.** Tables that cannot be opened. Damaged images are reported by the [image checks](images.md).

For example, a zip of radar captures with one cut-off recording, one missing recording and a failed download:

```
✖  1 file not the size of the others                capture_012.bin: 200,000 bytes (others: 524,288 bytes, 38.1% of that)
✖  1 file whose content does not match the extension calib.npy contains an HTML page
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
