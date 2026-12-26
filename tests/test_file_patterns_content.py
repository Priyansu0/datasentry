"""Naming plans (settings × repeats) and content checks on folders and zips of raw recordings."""

from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import pytest

import datasentry
from datasentry.io.loader import FileDataset, load
from datasentry.io.naming import analyse, repeats_are_intended, split_repeat, token_key

SIZE = 64 * 1024
SETTINGS = ["F10", "F30", "F50", "F65.5", "N62", "N64", "Quasi-CW"]


def recording(seed: int, scale: float = 200.0, size: int = SIZE) -> bytes:
    """Raw 16-bit samples, like an ADC capture: no two recordings are the same."""
    values = np.random.default_rng(seed).normal(0, scale, size // 2)
    return np.clip(values, -32768, 32767).astype("<i2").tobytes()


def campaign(**changes: bytes | None) -> dict[str, bytes]:
    """Every setting with 1Tx and 2Tx, three recordings each: 'F10 1Tx.bin', 'F10 1Tx (2).bin' ..."""
    files, seed = {}, 0
    for setting in SETTINGS:
        for tx in ("1Tx", "2Tx"):
            for rep in ("", " (2)", " (3)"):
                seed += 1
                files[f"{setting} {tx}{rep}.bin"] = recording(seed)
    for name, content in changes.items():
        if content is None:
            files.pop(name)
        else:
            files[name] = content
    return files


def as_zip(files: dict[str, bytes], target: Path, wrapper: str = "run_12;24,at115cm/") -> Path:
    with zipfile.ZipFile(target, "w", zipfile.ZIP_STORED) as z:
        for name, content in files.items():
            z.writestr(wrapper + name, content)
    return target


def found(source) -> dict[str, datasentry.Issue]:
    return {i.code: i for i in datasentry.inspect(source).issues}


# ---------------------------------------------------------------- naming plans
def test_split_repeat_and_token_key() -> None:
    assert split_repeat("F65 1Tx (3)") == ("F65 1Tx", 3)
    assert split_repeat("F65 1Tx") == ("F65 1Tx", 1)
    assert token_key("1tx") == token_key("1Tx") == token_key("1-TX") == "1tx"
    assert token_key("F59.5") == "f59.5"


def test_planned_repeats_versus_accidental_copies() -> None:
    planned = [f"{s} {t}{r}" for s in SETTINGS for t in ("1Tx", "2Tx") for r in ("", " (2)", " (3)")]
    assert repeats_are_intended(planned)
    # How many repeats varies by setting: still planned, as long as each counts up from the plain name.
    varied = ["a", "a (2)", "a (3)", "b", "b (2)", "b (3)", "b (4)", "c", "c (2)", "d"]
    assert repeats_are_intended(varied)
    accidental = [f"photo_{i}" for i in range(20)] + ["photo_3 (1)", "photo_7 (1)"]
    assert not repeats_are_intended(accidental)


def test_analyse_finds_missing_combination_and_spellings() -> None:
    names = [n[:-4] for n in campaign(**{f"F50 2Tx{r}.bin": None for r in ("", " (2)", " (3)")})]
    names = [n.replace("F10 1Tx", "F10 1tx") for n in names]
    plan = analyse(names)
    assert plan.repeats_intended and plan.usual_repeats == 3 and not plan.uneven_repeats
    assert plan.factors == [SETTINGS, ["1Tx", "2Tx"]] and plan.combinations == 14
    assert plan.missing == ["F50 2Tx"]
    assert [(s.variant, s.usual, len(s.variant_names)) for s in plan.spellings] == [("1tx", "1Tx", 3)]


def test_names_that_are_identifiers_are_not_a_plan() -> None:
    plan = analyse([f"cat {i:04d}" for i in range(30)] + [f"dog {i:04d}" for i in range(30, 50)])
    assert plan.missing == [] and plan.factors == []


# ---------------------------------------------------------------- the radar campaign
def test_clean_campaign_has_no_findings_from_folder_and_zip(tmp_path: Path) -> None:
    folder = tmp_path / "clean"
    folder.mkdir()
    for name, content in campaign().items():
        (folder / name).write_bytes(content)
    assert found(folder) == {}
    archive = as_zip(campaign(), tmp_path / "clean.zip", wrapper="clean/")
    ds = load(archive)
    assert isinstance(ds, FileDataset) and ds.root is None and ds.wrapper == "clean"
    assert found(ds) == {}


def test_every_planted_mistake_is_found_in_a_zip(tmp_path: Path) -> None:
    base = campaign()
    loud = np.clip(np.frombuffer(base["N62 1Tx (3).bin"], "<i2").astype(np.int64) * 400, -32768, 32767)
    padded = bytearray(base["N64 2Tx.bin"])
    padded[SIZE // 2:] = bytes(SIZE // 2)
    files = campaign(**{
        "F30 1Tx (2).bin": None,                              # a repeat never recorded
        "F10 2Tx (3).bin": base["F10 2Tx.bin"],               # the same recording saved twice
        "F50 1Tx (3).bin": base["N62 2Tx.bin"],               # a recording saved under another setting
        "F50 2Tx.bin": base["F50 2Tx.bin"][: SIZE // 2],      # cut off
        "N64 2Tx.bin": bytes(padded),                         # rest filled with zeros
        "F65.5 1Tx (2).bin": bytes(SIZE),                     # nothing recorded
        "N62 1Tx (3).bin": loud.astype("<i2").tobytes(),      # saturated receiver
        "Quasi-CW 2Tx.bin": None,
        "Quasi-CW 2TX.bin": base["Quasi-CW 2Tx.bin"],         # spelled differently
        "N62 2Tx (2).bin": b"<!DOCTYPE html><html>Not found</html>",  # failed download
    })
    for rep in ("", " (2)", " (3)"):
        files.pop(f"N64 1Tx{rep}.bin")                        # a whole combination missing
    issues = found(as_zip(files, tmp_path / "planted.zip"))

    assert issues["files.uneven_repeats"].examples == ["F30 1Tx: 2 of 3 recordings (no 'F30 1Tx (2)')"]
    dup = issues["files.duplicate_content"]
    assert dup.severity == "critical", "the same bytes under two settings means a wrong label"
    assert dup.examples == ["F50 1Tx (3).bin = N62 2Tx.bin", "F10 2Tx.bin = F10 2Tx (3).bin"]
    assert any(e.startswith("F50 2Tx.bin: 32,768 bytes") for e in issues["files.size_mismatch"].examples)
    assert issues["files.zero_padded"].examples == ["N64 2Tx.bin: last 32.0 KB are zeros (50% of the file)"]
    assert issues["files.blank_content"].examples == ["F65.5 1Tx (2).bin: every byte is 0x00"]
    outlier = issues["files.content_outliers"].examples
    assert len(outlier) == 1 and outlier[0].startswith("N62 1Tx (3).bin:") and "saturation" in outlier[0]
    assert issues["files.inconsistent_spelling"].examples[0].startswith("'2TX' in 1 file, e.g. Quasi-CW 2TX.bin")
    assert issues["files.wrong_content"].examples == ["N62 2Tx (2).bin contains an HTML page"]
    assert issues["files.missing_combinations"].examples == [
        "N64 1Tx: no files (the others have 3 recordings each)"]
    awkward = issues["files.awkward_names"]
    assert awkward.severity == "info" and awkward.examples == ["run_12;24,at115cm/ (comma, semicolon)"]
    assert "files.leftover_copies" not in issues, "(2) and (3) are planned repeats here, not copies"


def test_duplicate_under_another_setting_is_critical(tmp_path: Path) -> None:
    base = campaign()
    issues = found(as_zip(campaign(**{"F50 1Tx (3).bin": base["N64 1Tx.bin"]}), tmp_path / "d.zip"))
    dup = issues["files.duplicate_content"]
    assert dup.severity == "critical" and dup.examples == ["F50 1Tx (3).bin = N64 1Tx.bin"]
    repeat_only = found(as_zip(campaign(**{"F10 2Tx (3).bin": base["F10 2Tx.bin"]}), tmp_path / "r.zip"))
    assert repeat_only["files.duplicate_content"].severity == "warning"


def test_a_whole_setting_that_differs_is_information_not_damage(tmp_path: Path) -> None:
    changes = {f"N64 1Tx{r}.bin": recording(900 + i, scale=20.0) for i, r in enumerate(("", " (2)", " (3)"))}
    issues = found(as_zip(campaign(**changes), tmp_path / "quiet.zip"))
    assert "files.content_outliers" not in issues
    info = issues["files.distinct_settings"]
    assert info.severity == "info" and info.examples[0].startswith("N64 1Tx (3 recordings): ")


def test_case_clash_inside_a_zip(tmp_path: Path) -> None:
    files = {f"cap_{i:02d}.bin": recording(i) for i in range(1, 8)}
    archive = as_zip(files, tmp_path / "c.zip", wrapper="")
    with zipfile.ZipFile(archive, "a") as z:
        z.writestr("CAP_03.bin", recording(99))
    issue = found(archive)["files.case_clash"]
    assert issue.examples == ["cap_03.bin and CAP_03.bin"] or issue.examples == ["CAP_03.bin and cap_03.bin"]


def test_results_folder_does_not_turn_recordings_into_an_image_dataset(tmp_path: Path, monkeypatch) -> None:
    from conftest import make_image

    folder = tmp_path / "session"
    folder.mkdir()
    for name, content in campaign().items():
        (folder / name).write_bytes(content)
    (folder / "results").mkdir()
    for i in range(5):
        make_image(folder / "results" / f"fig{i}.png")
    (folder / "results" / "summary.csv").write_text("file,snr\na,1\n")
    report = datasentry.inspect(folder)
    assert report.kind == "files" and report.files_profile.total_files == 42
    assert report.notes[0] == "Left out 6 files in results/, which look like analysis output rather than data."
    assert not report.issues


@pytest.mark.parametrize("ext", [".bin", ".dat", ""])
def test_html_saved_under_any_data_extension(ext: str) -> None:
    from datasentry.io.signatures import problem

    assert problem(ext, b"<!DOCTYPE html><html>") == ("contains an HTML page", "HTML page")
    assert problem(".html", b"<!DOCTYPE html><html>") is None
