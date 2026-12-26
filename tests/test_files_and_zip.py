from __future__ import annotations

import gc
import random
import shutil
import zipfile
from pathlib import Path

import pandas as pd
import pytest
from conftest import codes, make_image
from typer.testing import CliRunner

import datasentry
from datasentry.cli.main import app
from datasentry.detectors.base import FilesContext
from datasentry.detectors.files import FileNamesDetector, FileSizeDetector
from datasentry.errors import DataSentryError, DatasetLoadError
from datasentry.io.filenames import copy_of, natural_key, parse_numbered, ranges
from datasentry.io.loader import FileEntry, ImageDataset, load
from datasentry.renamer import plan_names, rename


def zip_dir(folder: Path, target: Path, prefix: str = "") -> Path:
    with zipfile.ZipFile(target, "w") as z:
        for p in sorted(folder.rglob("*")):
            if p.is_file():
                z.write(p, prefix + p.relative_to(folder).as_posix())
    return target


def check(names, sizes=None, detector=FileNamesDetector, **thresholds):
    files = [FileEntry(n, 1000 if sizes is None else s) for n, s in zip(names, sizes or names, strict=True)]
    cfg = datasentry.Config(thresholds=thresholds)
    return {i.code: i for i in detector().run(FilesContext(dataset=None, files=files, config=cfg))}


# ---------------------------------------------------------------- zip loading
def test_zip_of_images_matches_folder(image_dir: Path, tmp_path: Path) -> None:
    z = zip_dir(image_dir, tmp_path / "pics.zip", prefix="wrapper/pics/")
    a, b = datasentry.inspect(image_dir), datasentry.inspect(z)
    assert codes(a) == codes(b) and a.score == b.score
    assert b.name == "pics" and b.source == str(z) and b.image_profile.readable_images == 40


def test_zip_of_splits_names_file_lines(split_dir: Path, tmp_path: Path) -> None:
    r = datasentry.inspect(zip_dir(split_dir, tmp_path / "s.zip"), target="label")
    assert [s.name for s in r.splits] == ["train", "test"]
    overlap = r.issues_for(code="leakage.split_overlap")[0]
    assert "of test.csv" in overlap.example_locations[0]


def test_zip_temporary_files_are_removed(image_dir: Path, tmp_path: Path) -> None:
    ds = load(zip_dir(image_dir, tmp_path / "p.zip"))
    assert isinstance(ds, ImageDataset)
    root = ds.root
    assert root.exists()
    del ds
    gc.collect()
    assert not root.exists()


def test_single_class_folder_keeps_its_label(tmp_path: Path) -> None:
    make_image(tmp_path / "d" / "cat" / "a.png")
    ds = load(zip_dir(tmp_path / "d", tmp_path / "d.zip"))
    assert {i.label for i in ds.items} == {"cat"}


def test_mac_metadata_is_ignored(tmp_path: Path) -> None:
    with zipfile.ZipFile(tmp_path / "m.zip", "w") as z:
        z.writestr("d.csv", "a,b\n1,2\n3,4\n")
        z.writestr("__MACOSX/._d.csv", "junk")
        z.writestr(".DS_Store", "junk")
    assert load(tmp_path / "m.zip").splits["d"].shape == (2, 2)


@pytest.mark.parametrize("name", ["../evil.csv", "/etc/evil.csv", "..\\evil.csv", "C:\\evil.csv"])
def test_unsafe_paths_are_refused(tmp_path: Path, name: str) -> None:
    with zipfile.ZipFile(tmp_path / "x.zip", "w") as z:
        z.writestr(name, "a\n1\n")
    with pytest.raises(DatasetLoadError, match="unsafe path"):
        load(tmp_path / "x.zip")
    assert not (tmp_path.parent / "evil.csv").exists()


def test_bad_archives(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "bad.zip").write_bytes(b"not a zip")
    with pytest.raises(DatasetLoadError, match="Could not open"):
        load(tmp_path / "bad.zip")
    with zipfile.ZipFile(tmp_path / "empty.zip", "w"):
        pass
    with pytest.raises(DatasetLoadError, match="no files"):
        load(tmp_path / "empty.zip")
    with zipfile.ZipFile(tmp_path / "other.zip", "w") as z:
        z.writestr("a.bin", "x")
    other = load(tmp_path / "other.zip")
    assert other.kind == "files" and [f.path for f in other.data_files] == ["a.bin"]
    monkeypatch.setattr("datasentry.io.archive.BOMB_MIN_BYTES", 1000)
    with zipfile.ZipFile(tmp_path / "bomb.zip", "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("a.csv", "0" * 5_000_000)
    with pytest.raises(DatasetLoadError, match="expands"):
        load(tmp_path / "bomb.zip")


def test_encrypted_zip(tmp_path: Path) -> None:
    p = tmp_path / "e.zip"
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("a.csv", "a\n1\n")
    raw = bytearray(p.read_bytes())
    raw[raw.index(b"PK\x01\x02") + 8] |= 1  # encryption flag in the central directory
    p.write_bytes(raw)
    with pytest.raises(DatasetLoadError, match="password"):
        load(p)


def test_many_parts_become_one_table_and_bad_file_is_reported(tmp_path: Path) -> None:
    d = tmp_path / "parts"
    d.mkdir()
    for i in range(1, 31):
        pd.DataFrame({"a": range(20), "b": range(i, i + 20)}).to_csv(d / f"part_{i:03d}.csv", index=False)
    (d / "part_007.csv").write_text("")
    r = datasentry.inspect(zip_dir(d, tmp_path / "parts.zip"))
    assert [s.rows for s in r.splits] == [29 * 20]
    assert "part_007.csv" in r.issues_for(code="files.unreadable")[0].examples[0]
    with pytest.raises(DataSentryError, match="one file at a time"):
        datasentry.fix(d)


def test_tables_in_subfolders_and_equal_stems(tmp_path: Path) -> None:
    for sub in ("jan", "feb"):
        (tmp_path / sub).mkdir()
        pd.DataFrame({"a": [1, 2]}).to_csv(tmp_path / sub / "sales.csv", index=False)
    assert set(load(tmp_path).splits) == {"jan/sales.csv", "feb/sales.csv"}


# ---------------------------------------------------------------- names
def test_name_parsing() -> None:
    assert parse_numbered("img12_034b").number == 34
    for stem in ("2024-01-31", "log_20240131", "3f2a9c1be07d4a55", "id_1700000000000", "cover"):
        assert parse_numbered(stem) is None, stem
    assert copy_of("a (1)") == copy_of("a - Copy") == copy_of("Copy of a") == "a"
    assert sorted(["b10", "b2", "a", "3"], key=natural_key) == ["3", "a", "b2", "b10"]
    assert ranges([4, 5, 6, 9]) == "4-6, 9"


def test_sequence_gaps() -> None:
    found = check([f"img_{i:03d}.jpg" for i in range(1, 51) if i not in (7, 8, 20)])
    assert set(found) == {"files.sequence_gaps"}
    assert "7-8, 20" in found["files.sequence_gaps"].examples[0]


def test_no_false_gaps() -> None:
    shared = [f"{'test' if i % 5 == 0 else 'train'}/{i:03d}.jpg" for i in range(1, 101)]
    classes = [f"train/{'cat' if i % 3 else 'dog'}/{i:03d}.jpg" for i in range(1, 101)]
    ids = [f"user_{i * 37:05d}.jpg" for i in range(1, 60)]
    dates = [f"2024-01-{i:02d}.csv" for i in range(1, 32) if i % 7]
    for names in (shared, classes, ids, dates):
        assert not check(names), names[:3]


def test_gap_in_one_class_with_its_own_numbering() -> None:
    names = [f"{c}/{i:03d}.jpg" for c in ("cat", "dog") for i in range(1, 31) if (c, i) != ("dog", 9)]
    assert "dog/#.jpg: 9" in check(names)["files.sequence_gaps"].examples[0]


def test_repeated_padding_copies_and_mixed() -> None:
    names = [f"img_{i}.jpg" for i in range(1, 21)] + ["img_001.jpg", "img_3 (1).jpg", "holiday.jpg"]
    assert set(check(names)) == {"files.repeated_numbers", "files.unpadded_numbers", "files.leftover_copies",
                                 "files.mixed_names"}


# ---------------------------------------------------------------- sizes
def test_size_outliers() -> None:
    names = [f"{i:02d}.jpg" for i in range(20)]
    sizes = [100_000 + 500 * i for i in range(20)]
    assert not check(names, sizes, FileSizeDetector)
    sizes[4] = 900
    issue = check(names, sizes, FileSizeDetector)["files.size_outliers"]
    assert issue.examples[0].startswith("04.jpg: 900 B") and issue.confidence == "suspected"


def test_strict_size_ratio_and_short_last_part() -> None:
    names = [f"part_{i:02d}.csv" for i in range(1, 11)]
    sizes = [1000] * 9 + [50]
    assert not check(names, sizes, FileSizeDetector)
    sizes[2] = 1300
    assert not check(names, sizes, FileSizeDetector)
    issue = check(names, sizes, FileSizeDetector, file_size_ratio=1.1)["files.size_outliers"]
    assert len(issue.examples) == 1 and issue.confidence == "confirmed"


# ---------------------------------------------------------------- rename
def plan(*names: str, **kw):
    return plan_names([FileEntry(n, 1) for n in names], "my set", **kw)


def test_plan_natural_order_and_kept_files() -> None:
    names, _ = plan("cat/IMG 10.jpg", "cat/IMG 2.jpg", "cat/IMG 2.jpg.json", "cat/README.md")
    assert names == {"cat/IMG 10.jpg": "cat/cat_0002.jpg", "cat/IMG 2.jpg": "cat/cat_0001.jpg",
                     "cat/IMG 2.jpg.json": "cat/cat_0001.jpg.json", "cat/README.md": "cat/README.md"}
    assert plan("train.csv", "test.csv")[0] == {"train.csv": "train.csv", "test.csv": "test.csv"}


def test_plan_keeps_images_labels_and_masks_paired() -> None:
    names, warnings = plan("images/train/7.jpg", "images/train/9.jpg", "labels/train/7.txt", "labels/train/9.txt",
                           "masks/train/7.png", "masks/train/9.png", "labels/classes.txt")
    assert names["images/train/9.jpg"] == "images/train/train_0002.jpg"
    assert names["labels/train/9.txt"] == "labels/train/train_0002.txt"
    assert names["masks/train/9.png"] == "masks/train/train_0002.png"
    assert names["labels/classes.txt"] == "labels/classes.txt" and not warnings
    assert plan("images/1.jpg", "images/2.jpg", "masks/1.png")[1]


@pytest.mark.parametrize("pattern", ["{folder}", "{x}_{n}", "a/{n}", "{n", "{n.real}{"])
def test_bad_patterns(pattern: str) -> None:
    with pytest.raises(DataSentryError):
        plan("a1.jpg", "a2.jpg", pattern=pattern)


def test_rename_zip_round_trip(image_dir: Path, tmp_path: Path) -> None:
    (image_dir / "train" / "cat" / "cat3.png").unlink()
    src = zip_dir(image_dir, tmp_path / "p.zip")
    before = src.read_bytes()
    assert {"files.sequence_gaps", "files.unpadded_numbers"} <= codes(datasentry.inspect(src))
    result = rename(src, tmp_path / "out.zip")
    assert src.read_bytes() == before and result.mapping.exists() and len(result.renamed) == 39
    after = datasentry.inspect(tmp_path / "out.zip")
    assert after.rows == 39 and not [c for c in codes(after) if c.startswith("files.")]
    mapping = pd.read_csv(result.mapping).set_index("old_name")["new_name"]
    with zipfile.ZipFile(src) as a, zipfile.ZipFile(tmp_path / "out.zip") as b:
        assert all(a.read(old) == b.read(new) for old, new in mapping.items())


def test_rename_never_overwrites(tmp_path: Path) -> None:
    d = tmp_path / "d"
    d.mkdir()
    for i in (1, 2):
        (d / f"{i}.wav").write_text(str(i))
    (d / "labels.csv").write_text("file,label\n1.wav,a\n")
    with pytest.raises(DataSentryError, match="inside"):
        rename(d, d / "out")
    with pytest.raises(DataSentryError, match="exists"):
        rename(d, tmp_path)
    assert rename(d, dry_run=True).output is None and len(list(tmp_path.iterdir())) == 1


def test_rename_warns_about_references(tmp_path: Path) -> None:
    d = tmp_path / "d"
    make_image(d / "1.png")
    make_image(d / "2.png", seed=1)
    (d / "labels.csv").write_text("file,label\n1.png,a\n")
    assert "labels.csv" in rename(d, dry_run=True).warnings[0]


def test_cli(image_dir: Path, tmp_path: Path) -> None:
    src = tmp_path / "in"
    shutil.move(image_dir, src)
    run = CliRunner().invoke
    r = run(app, ["rename", str(src), "--dry-run"])
    assert r.exit_code == 0 and "nothing was written" in r.output
    assert run(app, ["rename", str(src)]).exit_code == 0
    assert (tmp_path / "in-renamed" / "train" / "cat" / "cat_0001.png").exists()
    assert run(app, ["rename", str(src)]).exit_code == 2
    r = run(app, ["inspect", str(zip_dir(src, tmp_path / "z.zip")), "--no-report"])
    assert r.exit_code == 0 and "sort" in r.output


# ---------------------------------------------------------------- folders of other files
def write(root: Path, files: dict[str, bytes | str]) -> Path:
    for name, content in files.items():
        p = root / name
        p.parent.mkdir(parents=True, exist_ok=True)
        (p.write_text if isinstance(content, str) else p.write_bytes)(content)
    return root


def noise(size: int, seed: int) -> bytes:
    """Random bytes, like a real recording: no two files are equal and none is blank."""
    return random.Random(seed).randbytes(size)


def captures(n: int = 12, size: int = 2048, **changes: bytes) -> dict[str, bytes]:
    files = {f"cap_{i:03d}.bin": noise(size, i) for i in range(1, n + 1)}
    files.update(changes)
    return files


def test_folder_of_captures_is_a_files_report(tmp_path: Path) -> None:
    files = captures(**{"cap_005.bin": noise(900, 5)})
    del files["cap_008.bin"]
    report = datasentry.inspect(write(tmp_path / "radar", files))
    assert report.kind == "files" and report.rows == 11 and report.files_profile.types[".bin"].files == 11
    found = {i.code: i for i in report.issues}
    assert set(found) == {"files.size_mismatch", "files.sequence_gaps"}
    issue = found["files.size_mismatch"]
    assert issue.severity == "critical" and issue.confidence == "confirmed" and issue.unit == "files"
    assert issue.examples == ["cap_005.bin: 900 bytes (others: 2,048 bytes, 43.9% of that)"]
    assert "(1 smaller)" in issue.description
    text, md, html = report.summary(), report.to_markdown(), report.to_html()
    assert "Files: 11 files" in text and "Files: 11 files" in md
    assert 'id="files"' in html and "of files" in html and 'href="#columns"' not in html


def test_equal_size_files_are_clean_and_tables_are_exempt(tmp_path: Path) -> None:
    assert not datasentry.inspect(write(tmp_path / "ok", captures())).issues
    names = [f"part_{i}.csv" for i in range(1, 9)]
    assert "files.size_mismatch" not in check(names, [1000] * 7 + [700], FileSizeDetector)


def test_empty_wrong_content_and_stray_files(tmp_path: Path) -> None:
    files = captures(20)
    files.update({
        "cap_021.bin": b"",
        "notes.docx": b"PK\x03\x04" + b"\x00" * 50,
        "README.md": "about this data",
    })
    write(tmp_path / "raw", files)
    write(tmp_path / "arrays", {
        "a.npy": b"\x93NUMPY" + b"\x00" * 100,
        "b.npy": "<!DOCTYPE html><html><body>Access denied</body></html>",
        "c.npy": b"\x89PNG\r\n\x1a\n" + b"\x00" * 30,
        "d.csv": b"\x00\x01\x02\x03binary",
        "e.json": '{"fine": true}',
    })
    raw = {i.code: i for i in datasentry.inspect(tmp_path / "raw").issues}
    assert raw["files.empty"].examples == ["cap_021.bin"] and raw["files.empty"].severity == "critical"
    assert [e.split(" (")[0] for e in raw["files.unexpected_types"].examples] == ["notes.docx"]
    arrays = datasentry.inspect(tmp_path / "arrays", disable=["file_integrity"])
    wrong = next(i for i in arrays.issues if i.code == "files.wrong_content")
    assert sorted(wrong.examples) == [
        "b.npy contains an HTML page", "c.npy contains a PNG image", "d.csv contains binary data, not text",
    ]
    assert wrong.severity == "critical"


@pytest.mark.parametrize(("ext", "head", "expected"), [
    (".jpg", b"\x89PNG\r\n\x1a\n....", ("contains a PNG image", "PNG image")),
    (".png", b"\x89PNG\r\n\x1a\n....", None),
    (".wav", b"RIFF\x00\x00\x00\x00WAVEfmt ", None),
    (".webp", b"RIFF\x00\x00\x00\x00WAVEfmt ", ("contains a WAV audio", "WAV audio")),
    (".h5", b"\x00\x01garbage\xff\xfe", ("does not start like an HDF5 file", "unknown data")),
    (".mat", b"\x00\x00\x00\x00v4 matrix", None),
    (".mat", b"PK\x03\x04", ("contains a zip archive", "zip archive")),
    (".csv", "naïve,ç\n1,2\n".encode("latin-1"), None),
    (".csv", "a,b\n".encode("utf-16"), None),
    (".json", b"<html><head></head></html>", ("contains an HTML page", "HTML page")),
    (".bin", b"\x00\x01\x02", None),
    (".npy", b"", None),
])
def test_content_signatures(ext: str, head: bytes, expected: tuple[str, str] | None) -> None:
    from datasentry.io.signatures import problem

    assert problem(ext, head) == expected


def test_missing_partner_files_and_shared_gaps(tmp_path: Path) -> None:
    files: dict[str, bytes | str] = {}
    for i in range(1, 11):
        if i == 6:
            continue  # missing from both: a gap
        files[f"cap_{i:02d}.bin"] = noise(512, i)
        if i != 3:
            files[f"cap_{i:02d}.json"] = '{"chirps": 128}'  # cap_03 lacks its settings
    report = datasentry.inspect(write(tmp_path / "run", files))
    assert report.kind == "files", "settings files next to captures are not a table dataset"
    found = {i.code: i for i in report.issues}
    assert found["files.missing_partner"].examples == ["cap_03: no .json file (has .bin)"]
    assert found["files.sequence_gaps"].examples == ["cap_#.bin/.json: 6 (numbers run from 1 to 10)"]


def test_images_with_labels_in_parallel_folders(tmp_path: Path) -> None:
    files = {f"images/{i}.dat": b"\x02" * 64 for i in range(1, 9)}
    files.update({f"labels/{i}.txt": "0 0.5 0.5 0.1 0.1" for i in range(1, 9) if i != 2})
    found = {i.code: i for i in datasentry.inspect(write(tmp_path / "det", files)).issues}
    assert found["files.missing_partner"].examples == ["2: no .txt file (has .dat)"]


def test_table_datasets_check_their_other_files(tmp_path: Path) -> None:
    files: dict[str, bytes | str] = captures(10, **{"cap_004.bin": noise(10, 4)})
    files["labels.csv"] = "file,label\n" + "".join(f"cap_{i:03d}.bin,{i % 2}\n" for i in range(1, 11))
    report = datasentry.inspect(write(tmp_path / "labelled", files))
    assert report.kind == "tabular" and report.files_profile.types[".bin"].files == 10
    assert "files.size_mismatch" in codes(report)
    assert "Files: 11 files" in report.summary()


def test_files_dataset_from_zip_and_python_api(tmp_path: Path) -> None:
    folder = write(tmp_path / "audio", {f"clip_{i}.wav": b"RIFF\x00\x00\x00\x00WAVE" + noise(100, i)
                                        for i in range(1, 7)})
    ds = load(zip_dir(folder, tmp_path / "audio.zip", prefix="audio/"))
    assert ds.kind == "files" and ds.name == "audio" and len(ds.data_files) == 6
    report = datasentry.inspect(ds)
    assert report.kind == "files" and not report.issues and report.files_profile.median_bytes == 112
    with pytest.raises(DataSentryError, match="not on image folders or other files"):
        datasentry.fix(tmp_path / "audio")


def test_compare_counts_files(tmp_path: Path) -> None:
    old = write(tmp_path / "old", captures(8))
    new = write(tmp_path / "new", captures(9))
    cmp = datasentry.compare(old, new)
    assert (cmp.kind, cmp.old_rows, cmp.new_rows) == ("files", 8, 9)
    assert "files 8 → 9" in cmp.to_markdown() and ">Files<" in cmp.to_html()
