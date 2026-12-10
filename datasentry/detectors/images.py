"""Image dataset checks: corrupt files, duplicates and cross-split leakage, sizes, labels."""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path

from .._utils import col_list, pct, plural
from ..models import Category, Confidence, Issue, Severity
from .base import Detector, ImageContext, register
from .imbalance import label_issues

EXT_FORMATS = {
    ".jpg": "JPEG", ".jpeg": "JPEG", ".png": "PNG", ".bmp": "BMP", ".gif": "GIF",
    ".webp": "WEBP", ".tif": "TIFF", ".tiff": "TIFF",
}


@register
class ImageIntegrityDetector(Detector):
    name = "image_integrity"
    scope = "image"
    description = "Unreadable, truncated or empty image files, and extensions that do not match the content."

    def run(self, ctx: ImageContext) -> list[Issue]:
        recs = ctx.records
        n = len(recs) or 1
        issues = []
        bad = [r for r in recs if not r.readable]
        if bad:
            issues.append(self.issue(
                "images.corrupt", f"{plural(len(bad), 'image')} cannot be decoded",
                severity=Severity.CRITICAL, category=Category.VALIDITY,
                description=f"{len(bad):,} files ({pct(len(bad) / n)}) are empty, truncated or not valid images.",
                why="Corrupt files crash data loaders mid-training, or are silently skipped so your "
                "dataset is smaller than you think.",
                suggestion="Delete or re-download these files.",
                fix_code="for path in BAD_FILES:\n    os.remove(path)",
                affected_rows=len(bad), affected_fraction=len(bad) / n,
                examples=[f"{r.path} — {r.error}" for r in bad[:10]],
                details={"files": [r.path for r in bad[:500]]},
            ))
        mismatched = [
            r for r in recs if r.readable and r.format
            and EXT_FORMATS.get(Path(r.path).suffix.lower()) not in (None, r.format)
        ]
        if mismatched:
            issues.append(self.issue(
                "images.extension_mismatch", f"{plural(len(mismatched), 'file')} with the wrong extension",
                severity=Severity.INFO, category=Category.VALIDITY,
                description=f"{len(mismatched):,} files have an extension that does not match their "
                "content (for example a JPEG saved as .png).",
                why="Most loaders sniff the real format, but some tools trust the extension and fail or "
                "decode the file incorrectly.",
                suggestion="Rename the files to match their actual format.",
                affected_rows=len(mismatched), affected_fraction=len(mismatched) / n,
                examples=[f"{r.path} is {r.format}" for r in mismatched[:10]],
            ))
        return issues


FLAT_HASHES = {"0000000000000000", "ffffffffffffffff"}
MAX_HAMMING = 5
MAX_BRIGHTNESS_DIFF = 12.0


def near_duplicate_groups(records: list, cross_split_only: bool = True) -> list[list]:
    """Group images whose 64-bit dHashes differ by at most MAX_HAMMING bits.

    Uses pigeonhole bucketing: split each hash into MAX_HAMMING + 1 chunks; two
    hashes within the distance share at least one identical chunk, so only
    images that share a chunk are compared.
    """
    n_chunks = MAX_HAMMING + 1
    width = 64 // n_chunks
    values = [int(r.dhash, 16) for r in records]
    parent = list(range(len(records)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    buckets: dict[tuple[int, int], list[int]] = defaultdict(list)
    for idx, v in enumerate(values):
        for c in range(n_chunks):
            buckets[(c, (v >> (c * width)) & ((1 << width) - 1))].append(idx)
    for members in buckets.values():
        if len(members) < 2 or len(members) > 500:  # huge buckets are flat/degenerate images
            continue
        for i_pos, i in enumerate(members):
            for j in members[i_pos + 1:]:
                if cross_split_only and records[i].split == records[j].split:
                    continue
                if records[i].md5 == records[j].md5:  # exact copies are reported separately
                    continue
                if find(i) == find(j):
                    continue
                if bin(values[i] ^ values[j]).count("1") > MAX_HAMMING:
                    continue
                bi, bj = records[i].brightness_mean or 0, records[j].brightness_mean or 0
                if abs(bi - bj) > MAX_BRIGHTNESS_DIFF:
                    continue
                parent[find(i)] = find(j)
    groups: dict[int, list] = defaultdict(list)
    for idx in range(len(records)):
        groups[find(idx)].append(records[idx])
    return [g for g in groups.values() if len(g) > 1]


@register
class ImageDuplicatesDetector(Detector):
    name = "image_duplicates"
    scope = "image"
    description = "Byte-identical and perceptually identical images within and across splits, and conflicting labels."

    def run(self, ctx: ImageContext) -> list[Issue]:
        recs = [r for r in ctx.records if r.md5]
        n = len(ctx.records) or 1
        issues = []
        by_md5: dict[str, list] = defaultdict(list)
        for r in recs:
            by_md5[r.md5].append(r)
        groups = [g for g in by_md5.values() if len(g) > 1]

        within = [g for g in groups if len({r.split for r in g}) == 1]
        extra = sum(len(g) - 1 for g in within)
        if extra:
            issues.append(self.issue(
                "images.duplicates", f"{plural(extra, 'duplicate image')}",
                severity=Severity.WARNING, category=Category.UNIQUENESS,
                description=f"{plural(extra, 'file')} {'is a' if extra == 1 else 'are'} byte-for-byte "
                f"cop{'y' if extra == 1 else 'ies'} of another image in the same split ({plural(len(within), 'group')}).",
                why="Duplicates over-weight some examples during training and inflate evaluation scores.",
                suggestion="Keep one file from each group.",
                affected_rows=extra, affected_fraction=extra / n,
                examples=[" = ".join(r.path for r in g[:3]) for g in within[:5]],
            ))

        across = [g for g in groups if len({r.split for r in g}) > 1]
        if across:
            files = sum(len(g) for g in across)
            issues.append(self.issue(
                "leakage.image_split_overlap",
                f"{plural(len(across), 'image')} appear in more than one split",
                severity=Severity.CRITICAL, category=Category.LEAKAGE,
                description=f"{len(across):,} images are byte-identical copies across "
                f"train/validation/test ({files:,} files).",
                why="The model is evaluated on images it was trained on, so test accuracy is overstated.",
                suggestion="Remove the copies from the validation/test splits.",
                affected_rows=files, affected_fraction=files / n,
                examples=[" = ".join(f"{r.path}" for r in g[:3]) for g in across[:5]],
            ))

        conflicting = [g for g in groups if len({r.label for r in g}) > 1]
        if conflicting:
            issues.append(self.issue(
                "images.conflicting_labels", f"{plural(len(conflicting), 'image')} filed under different classes",
                severity=Severity.CRITICAL, category=Category.CONSISTENCY,
                description=f"{plural(len(conflicting), 'image')} appear{'s' if len(conflicting) == 1 else ''} identically in more than one class folder.",
                why="The same input carries contradictory labels, which is pure label noise.",
                suggestion="Decide the correct class for each and remove the other copies.",
                examples=[", ".join(f"{r.path} ({r.label})" for r in g[:3]) for g in conflicting[:5]],
            ))

        # Perceptual (dHash) matches across splits that are not byte-identical
        near = near_duplicate_groups([r for r in recs if r.dhash and r.dhash not in FLAT_HASHES])
        near = [g for g in near if len({r.split for r in g}) > 1 and len({r.md5 for r in g}) > 1]
        if near:
            issues.append(self.issue(
                "leakage.image_near_duplicates",
                f"{plural(len(near), 'near-duplicate group')} span multiple splits",
                severity=Severity.WARNING, category=Category.LEAKAGE, confidence=Confidence.SUSPECTED,
                description=f"{len(near):,} groups of visually near-identical images (perceptual hashes within "
                f"{MAX_HAMMING} bits, different bytes — e.g. resized or re-encoded) are split across train/validation/test.",
                why="Resized or re-compressed copies leak just like exact copies.",
                suggestion="Review the groups and keep each image in a single split.",
                examples=[" ≈ ".join(r.path for r in g[:3]) for g in near[:5]],
            ))
        return issues


@register
class ImagePropertiesDetector(Detector):
    name = "image_properties"
    scope = "image"
    description = "Tiny images, extreme aspect ratios, mixed colour modes and blank images."

    def run(self, ctx: ImageContext) -> list[Issue]:
        ok = [r for r in ctx.records if r.readable and r.width and r.height]
        if not ok:
            return []
        n = len(ok)
        issues = []
        min_side = ctx.config.thresholds.min_image_side
        tiny = [r for r in ok if min(r.width, r.height) < min_side]  # type: ignore[type-var]
        if tiny:
            issues.append(self.issue(
                "images.tiny", f"{plural(len(tiny), 'image')} smaller than {min_side}px",
                severity=Severity.WARNING, category=Category.VALIDITY,
                description=f"{plural(len(tiny), 'image')} {'has' if len(tiny) == 1 else 'have'} a side shorter than {min_side} pixels.",
                why="Very small images are often thumbnails, icons or failed downloads and contain "
                "too little detail to learn from once resized.",
                suggestion="Check these files; remove them or replace them with full-size versions.",
                affected_rows=len(tiny), affected_fraction=len(tiny) / n,
                examples=[f"{r.path} ({r.width}×{r.height})" for r in tiny[:10]],
            ))
        extreme = [r for r in ok if max(r.width, r.height) / max(1, min(r.width, r.height)) > 4]  # type: ignore[type-var]
        if extreme:
            issues.append(self.issue(
                "images.aspect_ratio", f"{plural(len(extreme), 'image')} with extreme aspect ratios",
                severity=Severity.INFO, category=Category.VALIDITY,
                description=f"{len(extreme):,} images are more than 4× wider than tall (or vice versa).",
                why="Resizing to a square input distorts these images heavily; they may be banners or "
                "stitched panoramas that do not belong in the dataset.",
                suggestion="Pad instead of stretching, or remove them.",
                affected_rows=len(extreme), affected_fraction=len(extreme) / n,
                examples=[f"{r.path} ({r.width}×{r.height})" for r in extreme[:10]],
            ))
        modes = Counter(r.mode for r in ok)
        if len(modes) > 1:
            main = modes.most_common(1)[0][0]
            odd = n - modes[main]
            issues.append(self.issue(
                "images.mixed_modes", f"Images use {len(modes)} colour modes",
                severity=Severity.WARNING if odd / n >= 0.01 else Severity.INFO,
                category=Category.CONSISTENCY,
                description="Colour modes: " + ", ".join(f"{m} ({c:,})" for m, c in modes.most_common()) + ".",
                why="Grayscale (L), palette (P) or alpha (RGBA) images produce tensors with a different "
                "number of channels and can crash batching or shift colour statistics.",
                suggestion=f"Convert everything to {main} when loading.",
                fix_code=f"img = Image.open(path).convert({main!r})",
                affected_rows=odd, affected_fraction=odd / n,
                details=dict(modes),
            ))
        blank = [r for r in ok if (r.brightness_std or 0) < 2.0]
        if blank:
            issues.append(self.issue(
                "images.blank", f"{plural(len(blank), 'image')} {'looks' if len(blank) == 1 else 'look'} blank",
                severity=Severity.WARNING, category=Category.VALIDITY, confidence=Confidence.SUSPECTED,
                description=f"{len(blank):,} images are a single flat colour (almost no pixel variation).",
                why="Blank frames are usually capture or export failures and teach the model nothing.",
                suggestion="Review and remove them.",
                affected_rows=len(blank), affected_fraction=len(blank) / n,
                examples=[f"{r.path} (mean brightness {r.brightness_mean:.0f})" for r in blank[:10]],
            ))
        sizes = Counter((r.width, r.height) for r in ok)
        if len(sizes) > 1:
            (w, h), common = sizes.most_common(1)[0]
            issues.append(self.issue(
                "images.mixed_sizes", f"Images come in {len(sizes):,} different sizes",
                severity=Severity.INFO, category=Category.CONSISTENCY,
                description=f"The most common size is {w}×{h} ({pct(common / n)} of images).",
                why="This is normal for photos, but your pipeline must resize consistently, and very "
                "different source resolutions can correlate with class (a hidden shortcut).",
                suggestion="Resize in the data loader, and check that image size does not differ by class.",
            ))
        return issues


@register
class ImageLabelsDetector(Detector):
    name = "image_labels"
    scope = "image"
    description = "Class balance, rare classes, empty class folders, classes missing from a split, stray files."

    def run(self, ctx: ImageContext) -> list[Issue]:
        ds = ctx.dataset
        issues: list[Issue] = []
        labeled = [r for r in ctx.records if r.label is not None]
        unlabeled = len(ctx.records) - len(labeled)
        if unlabeled and labeled:
            issues.append(self.issue(
                "images.unlabeled", f"{plural(unlabeled, 'image')} outside any class folder",
                severity=Severity.WARNING, category=Category.COMPLETENESS,
                description=f"{unlabeled:,} images sit directly in a split folder instead of a class folder.",
                why="Folder-based loaders such as torchvision ImageFolder either ignore these files or fail.",
                suggestion="Move them into the right class folder.",
                affected_rows=unlabeled,
            ))
        if labeled:
            train = [r for r in labeled if r.split == "train"] or labeled
            counts = Counter(r.label for r in train)
            issues.extend(label_issues(self, counts, ctx.config.thresholds, target_name="class distribution", unit="images"))
            if ds.is_split:
                by_split = defaultdict(set)
                for r in labeled:
                    by_split[r.split].add(r.label)
                train_classes = by_split.get("train", set())
                for split, classes in by_split.items():
                    if split == "train" or not train_classes:
                        continue
                    missing_in_train = sorted(classes - train_classes)
                    if missing_in_train:
                        issues.append(self.issue(
                            "images.classes_missing_from_train",
                            f"'{split}' has classes that are not in 'train'",
                            severity=Severity.CRITICAL, category=Category.CONSISTENCY,
                            description=f"{col_list(missing_in_train)} appear in '{split}' but not in 'train'.",
                            why="The model can never predict a class it was not trained on.",
                            suggestion="Add training examples for these classes or remove them from evaluation.",
                            split=split,
                        ))
                    missing_in_split = sorted(train_classes - classes)
                    if missing_in_split:
                        issues.append(self.issue(
                            "images.classes_missing_from_split",
                            f"'{split}' is missing {plural(len(missing_in_split), 'class', 'es')}",
                            severity=Severity.WARNING, category=Category.CONSISTENCY,
                            description=f"{col_list(missing_in_split)} have training images but none in '{split}'.",
                            why="Performance on these classes is never measured.",
                            suggestion="Use a stratified split so every class appears in every split.",
                            split=split,
                        ))
        if ds.empty_class_dirs:
            issues.append(self.issue(
                "images.empty_class_folder", f"{plural(len(ds.empty_class_dirs), 'empty class folder')}",
                severity=Severity.WARNING, category=Category.COMPLETENESS,
                description=f"{col_list(ds.empty_class_dirs)} contain{'s' if len(ds.empty_class_dirs) == 1 else ''} no images.",
                why="Folder-based loaders create a class index for empty folders, shifting label numbers "
                "and adding a class the model never sees.",
                suggestion="Delete empty folders or add images to them.",
            ))
        if ds.non_image_files:
            issues.append(self.issue(
                "images.non_image_files", f"{plural(len(ds.non_image_files), 'non-image file')} in the dataset",
                severity=Severity.INFO, category=Category.VALIDITY,
                description=f"Files such as {col_list(ds.non_image_files, 3)} are not images.",
                why="Stray files can break loaders that assume every file is an image.",
                suggestion="Move metadata files out of the class folders.",
                examples=ds.non_image_files[:10],
            ))
        return issues
