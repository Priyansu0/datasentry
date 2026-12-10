from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(0)


@pytest.fixture
def clean_df(rng: np.random.Generator) -> pd.DataFrame:
    """A well-behaved dataset that should produce no warnings or critical issues."""
    n = 400
    label = rng.choice(["a", "b", "c"], n)
    return pd.DataFrame({
        "x1": rng.normal(0, 1, n),
        "x2": rng.normal(5, 2, n),
        "count": rng.poisson(3, n),
        "color": rng.choice(["red", "green", "blue"], n),
        "label": label,
    })


@pytest.fixture
def messy_df(rng: np.random.Generator) -> pd.DataFrame:
    n = 500
    df = pd.DataFrame({
        "user_id": np.arange(1, n + 1),
        "age": rng.integers(18, 80, n).astype(float),
        "income": rng.normal(50_000, 8_000, n),
        "city": rng.choice(["Paris", "paris ", "London", "Berlin"], n),
        "notes": ["?" if i % 9 == 0 else "fine" for i in range(n)],
        "const": 1,
        "empty": np.nan,
        "target": rng.choice(["yes", "no"], n, p=[0.1, 0.9]),
    })
    df.loc[:250, "age"] = np.nan  # > 40% missing → critical
    df.loc[3, "income"] = 5_000_000
    df["leak"] = (df["target"] == "yes").astype(int)
    return pd.concat([df, df.iloc[:12]], ignore_index=True)


def make_image(path: Path, size=(48, 48), color=(200, 50, 50), mode="RGB", seed: int = 0) -> None:
    from PIL import Image, ImageDraw

    path.parent.mkdir(parents=True, exist_ok=True)
    r = np.random.default_rng(seed)
    img = Image.new("RGB", size, color)
    d = ImageDraw.Draw(img)
    x0, y0 = (int(v) for v in r.integers(0, max(1, size[0] // 3), 2))
    d.rectangle([x0, y0, x0 + size[0] // 2, y0 + size[1] // 2], fill=tuple(int(c) for c in r.integers(0, 255, 3)))
    arr = np.asarray(img, dtype=np.int16) + r.integers(-20, 20, (size[1], size[0], 3))
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    if mode != "RGB":
        img = img.convert(mode)
    img.save(path)


@pytest.fixture
def image_dir(tmp_path: Path) -> Path:
    root = tmp_path / "imgs"
    seed = 0
    for split, counts in {"train": {"cat": 15, "dog": 15}, "test": {"cat": 5, "dog": 5}}.items():
        for cls, n in counts.items():
            for i in range(n):
                seed += 1
                make_image(root / split / cls / f"{cls}{i}.png", seed=seed)
    return root


@pytest.fixture
def broken_image_dir(image_dir: Path) -> Path:
    (image_dir / "train" / "cat" / "corrupt.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 30)
    (image_dir / "train" / "cat" / "empty.jpg").write_bytes(b"")
    shutil.copy(image_dir / "train" / "cat" / "cat0.png", image_dir / "test" / "cat" / "copy.png")
    shutil.copy(image_dir / "train" / "dog" / "dog0.png", image_dir / "train" / "cat" / "dog_in_cat.png")
    make_image(image_dir / "train" / "dog" / "tiny.png", size=(10, 10), seed=999)
    make_image(image_dir / "train" / "dog" / "gray.png", mode="L", seed=998)
    (image_dir / "train" / "bird").mkdir()
    (image_dir / "train" / "notes.txt").write_text("hello")
    from PIL import Image

    Image.new("RGB", (40, 40), (128, 128, 128)).save(image_dir / "train" / "dog" / "blank.png")
    Image.new("RGB", (200, 20), (10, 200, 10)).save(image_dir / "train" / "dog" / "banner.jpg")
    # JPEG content with a .png extension
    Image.new("RGB", (40, 40), (1, 2, 3)).save(image_dir / "train" / "dog" / "fake.png", format="JPEG")
    return image_dir


@pytest.fixture
def split_dir(tmp_path: Path, rng: np.random.Generator) -> Path:
    n = 600
    df = pd.DataFrame({
        "customer_id": rng.integers(1, 400, n),
        "amount": rng.normal(100, 20, n),
        "segment": rng.choice(["a", "b", "c"], n),
        "date": pd.date_range("2024-01-01", periods=n, freq="h").astype(str),
        "label": rng.choice([0, 1], n),
    })
    train, test = df.iloc[:450].copy(), df.iloc[450:].copy()
    test = pd.concat([test, train.iloc[:20]], ignore_index=True)
    test.loc[test.index[:5], "segment"] = "zzz"
    folder = tmp_path / "splits"
    folder.mkdir()
    train.to_csv(folder / "train.csv", index=False)
    test.to_csv(folder / "test.csv", index=False)
    return folder


def codes(report) -> set[str]:  # noqa: ANN001
    return {i.code for i in report.issues}
