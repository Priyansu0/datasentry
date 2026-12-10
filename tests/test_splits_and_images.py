from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from conftest import codes

import datasentry
from datasentry.models import Severity


def test_split_leakage(split_dir: Path) -> None:
    r = datasentry.inspect(split_dir, target="label")
    found = codes(r)
    assert {"leakage.split_overlap", "leakage.entity_overlap", "splits.unseen_categories"} <= found
    overlap = r.issues_for(code="leakage.split_overlap")[0]
    assert overlap.affected_rows == 20 and overlap.split == "test"
    assert overlap.severity == Severity.CRITICAL
    # Imbalance is only checked once, on train.
    assert all(i.split in (None, "train") for i in r.issues_for(code="imbalance.*"))


def test_schema_and_type_mismatch() -> None:
    rng = np.random.default_rng(0)
    train = pd.DataFrame({"a": rng.normal(size=100), "b": rng.normal(size=100), "label": [0, 1] * 50})
    test = pd.DataFrame({"a": ["low", "high"] * 25, "label": [0, 1] * 25})
    r = datasentry.inspect({"train": train, "test": test})
    assert {"splits.schema_mismatch", "splits.type_mismatch"} <= codes(r)
    assert r.issues_for(code="splits.schema_mismatch")[0].severity == Severity.CRITICAL


def test_label_and_feature_shift() -> None:
    rng = np.random.default_rng(1)
    train = pd.DataFrame({"x": rng.normal(0, 1, 1000), "label": rng.choice([0, 1], 1000, p=[0.5, 0.5])})
    test = pd.DataFrame({"x": rng.normal(3, 1, 400), "label": rng.choice([0, 1], 400, p=[0.9, 0.1])})
    found = codes(datasentry.inspect({"train": train, "test": test}))
    assert {"splits.label_shift", "splits.feature_shift"} <= found


def test_feature_overlap_with_different_labels() -> None:
    train = pd.DataFrame({"x": range(100), "y": [i % 7 for i in range(100)], "label": [0, 1] * 50})
    test = train.iloc[:10].copy()
    test["label"] = 1 - test["label"]
    assert "leakage.split_feature_overlap" in codes(datasentry.inspect({"train": train, "test": test}))


def test_temporal_overlap() -> None:
    dates = pd.date_range("2024-01-01", periods=400, freq="D")
    df = pd.DataFrame({"event_date": dates.astype(str), "v": np.arange(400.0) % 13, "label": [0, 1] * 200})
    shuffled = df.sample(frac=1, random_state=0)
    r = datasentry.inspect({"train": shuffled.iloc[:300], "test": shuffled.iloc[300:]})
    assert "leakage.temporal_overlap" in codes(r)


def test_cross_split_checks_skipped_for_unsplit_data(clean_df: pd.DataFrame) -> None:
    r = datasentry.inspect(clean_df)
    skipped = {s.detector for s in r.skipped_detectors}
    assert {"split_leakage", "split_consistency"} <= skipped


def test_clean_image_dataset(image_dir: Path) -> None:
    r = datasentry.inspect(image_dir)
    assert r.kind == "image"
    assert r.image_profile and r.image_profile.total_images == 40
    assert not r.critical and not r.warnings, [i.title for i in r.issues]


def test_broken_image_dataset(broken_image_dir: Path) -> None:
    r = datasentry.inspect(broken_image_dir)
    found = codes(r)
    expected = {
        "images.corrupt", "leakage.image_split_overlap", "images.conflicting_labels", "images.tiny",
        "images.mixed_modes", "images.empty_class_folder", "images.non_image_files", "images.blank",
        "images.aspect_ratio", "images.extension_mismatch", "images.duplicates", "images.mixed_sizes",
    }
    assert expected <= found, expected - found
    corrupt = r.issues_for(code="images.corrupt")[0]
    assert corrupt.affected_rows == 2
    assert r.image_profile.readable_images == r.image_profile.total_images - 2


def test_image_classes_missing_between_splits(tmp_path: Path) -> None:
    from conftest import make_image

    for i in range(12):
        make_image(tmp_path / "train" / "cat" / f"{i}.png", seed=i)
        make_image(tmp_path / "train" / "dog" / f"{i}.png", seed=100 + i)
        make_image(tmp_path / "test" / "cat" / f"{i}.png", seed=200 + i)
        make_image(tmp_path / "test" / "fox" / f"{i}.png", seed=300 + i)
    make_image(tmp_path / "test" / "loose.png", seed=999)
    found = codes(datasentry.inspect(tmp_path))
    assert {"images.classes_missing_from_train", "images.classes_missing_from_split", "images.unlabeled"} <= found


def test_image_near_duplicates_across_splits(tmp_path: Path) -> None:
    from conftest import make_image
    from PIL import Image

    for i in range(12):
        make_image(tmp_path / "train" / "a" / f"{i}.png", size=(64, 64), seed=i)
        make_image(tmp_path / "test" / "a" / f"{i}.png", size=(64, 64), seed=50 + i)
    Image.open(tmp_path / "train" / "a" / "0.png").resize((128, 128)).save(tmp_path / "test" / "a" / "resized.png")
    r = datasentry.inspect(tmp_path)
    assert "leakage.image_near_duplicates" in codes(r)
