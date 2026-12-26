"""Scan image files once, collecting the metadata every image detector needs."""

from __future__ import annotations

import hashlib
import io
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from ..detectors.base import ImageRecord
from ..io.loader import ImageDataset, ImageItem
from ..models import ImageProfile, NumericStats

Image = None
UnidentifiedImageError = OSError


def _load_pillow() -> bool:
    """Import Pillow when first needed; in the browser it is loaded only once a zip is scanned."""
    global Image, UnidentifiedImageError
    if Image is None:
        try:  # Pillow is a core dependency, but keep the import failure friendly.
            from PIL import Image as _image
            from PIL import ImageFile
            from PIL import UnidentifiedImageError as _unidentified
        except ImportError:  # pragma: no cover
            return False
        ImageFile.LOAD_TRUNCATED_IMAGES = False
        _image.MAX_IMAGE_PIXELS = 300_000_000
        Image, UnidentifiedImageError = _image, _unidentified
    return True


_load_pillow()


def dhash(image: Image.Image, size: int = 8) -> str:
    """Difference hash: robust to resizing, re-encoding and small brightness changes."""
    small = np.asarray(image.convert("L").resize((size + 1, size), Image.Resampling.BILINEAR), dtype=np.int16)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return f"{int(''.join('1' if b else '0' for b in bits), 2):016x}"


def scan_image(item: ImageItem, root) -> ImageRecord:  # noqa: ANN001
    rel = os.path.relpath(item.path, root)
    try:
        data = item.path.read_bytes()
    except OSError as exc:
        return ImageRecord(path=rel, split=item.split, label=item.label, bytes=0, error=str(exc))
    rec = ImageRecord(
        path=rel, split=item.split, label=item.label, bytes=len(data),
        md5=hashlib.md5(data, usedforsecurity=False).hexdigest() if data else None,
    )
    if not data:
        rec.error = "file is empty (0 bytes)"
        return rec
    if Image is None:  # pragma: no cover
        rec.error = "Pillow is not installed"
        return rec
    try:
        with Image.open(io.BytesIO(data)) as img:
            rec.format = img.format
            rec.width, rec.height = img.size
            rec.mode = img.mode
            img.load()
            rec.dhash = dhash(img)
            gray = np.asarray(img.convert("L").resize((32, 32)), dtype=float)
            rec.brightness_mean = float(gray.mean())
            rec.brightness_std = float(gray.std())
            rec.readable = True
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError, Image.DecompressionBombError) as exc:
        rec.readable = False
        rec.error = f"{type(exc).__name__}: {exc}"
    return rec


def scan_images(dataset: ImageDataset, workers: int | None = None) -> list[ImageRecord]:
    _load_pillow()
    workers = workers or min(16, (os.cpu_count() or 4) * 2)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(lambda it: scan_image(it, dataset.root), dataset.items))


def _stats(values: list[int]) -> NumericStats | None:
    if not values:
        return None
    a = np.asarray(values, dtype=float)
    return NumericStats(
        mean=float(a.mean()), std=float(a.std()), min=float(a.min()), p25=float(np.percentile(a, 25)),
        median=float(np.median(a)), p75=float(np.percentile(a, 75)), max=float(a.max()),
    )


def _split_order(name: str) -> tuple[int, str]:
    return ({"train": 0, "validation": 1, "test": 2}.get(name, 3), name)


def image_profile(records: list[ImageRecord]) -> ImageProfile:
    ok = [r for r in records if r.readable]
    classes: dict[str, Counter] = {}
    for r in records:
        classes.setdefault(r.split, Counter())[r.label or "(unlabeled)"] += 1
    rng = np.random.default_rng(0)
    sample = ok if len(ok) <= 2000 else [ok[i] for i in rng.choice(len(ok), 2000, replace=False)]
    return ImageProfile(
        total_images=len(records),
        readable_images=len(ok),
        total_bytes=sum(r.bytes for r in records),
        splits=dict(sorted(Counter(r.split for r in records).items(), key=lambda kv: _split_order(kv[0]))),
        classes={s: dict(c.most_common()) for s, c in sorted(classes.items(), key=lambda kv: _split_order(kv[0]))},
        formats=dict(Counter(r.format or "unknown" for r in ok)),
        modes=dict(Counter(r.mode or "unknown" for r in ok)),
        width=_stats([r.width for r in ok if r.width]),
        height=_stats([r.height for r in ok if r.height]),
        size_samples=[[r.width, r.height] for r in sample if r.width and r.height],
    )
