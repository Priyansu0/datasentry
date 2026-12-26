"""Checks on what is inside the files: identical copies, blank files, zero padding, unusual content.

These work for any binary format, including raw captures with no header (radar
.bin, ADC dumps), by comparing each file with the others in its folder. Each file
is read in sampled blocks, so a large archive is never loaded whole.
"""

from __future__ import annotations

import hashlib
import math
from collections import defaultdict
from dataclasses import dataclass
from typing import BinaryIO

import numpy as np

from .._utils import human_bytes, plural
from ..io import signatures
from ..io.filenames import natural_key, pair_group
from ..io.loader import IMAGE_EXTENSIONS, FileEntry
from ..io.naming import split_repeat
from ..models import Category, Confidence, Issue, Severity
from .base import Detector, FilesContext, register

BLOCK = 64 * 1024
SAMPLED_BLOCKS = 16
MAX_PROFILED_FILES = 20_000
MIN_GROUP = 8
# How far a file must be from the others to be reported: a robust z-score and a size of difference
# that matters in practice, so tiny differences in a very uniform folder are never reported.
OUTLIER_Z = 6.0
PADDING_SHARE = 0.05
PADDING_SHARE_ALONE = 0.25
# Formats whose bytes are compressed or structured, so byte statistics say little about them.
_PACKED = {".zip", ".gz", ".tgz", ".bz2", ".xz", ".7z", ".rar", ".zst", ".pdf", ".parquet", ".pq", ".feather",
           ".arrow", ".mp3", ".ogg", ".flac", ".m4a", ".mp4", ".mov", ".avi", ".mkv", ".webm", ".h5", ".hdf5",
           ".pt", ".pth", ".ckpt", ".pkl", ".pickle", ".joblib", ".onnx", ".tflite", ".sqlite", ".db"}
_DOCS = (".md", ".rst", ".txt", ".pdf", ".doc", ".docx")


def _is_text_like(f: FileEntry) -> bool:
    return f.is_table or f.extension in signatures.TEXT_EXTENSIONS or f.extension in _DOCS


@dataclass
class Profile:
    """Byte statistics of one file, from sampled blocks."""

    path: str
    blank_byte: int | None  # the only byte value in the file, if there is just one
    zero_share: float
    entropy: float  # bits per byte
    spread16: float | None  # standard deviation when read as little-endian 16-bit numbers
    clipped16: float | None  # share of 16-bit values at the limits (-32768, 32767)
    padding: int  # zero bytes at the end


def _blocks(fh: BinaryIO, size: int) -> list[bytes]:
    if size <= BLOCK * SAMPLED_BLOCKS:
        return [fh.read()]
    step = (size - BLOCK) / (SAMPLED_BLOCKS - 1)
    out = []
    for i in range(SAMPLED_BLOCKS):
        fh.seek(int(i * step) & ~1)  # even offsets keep 16-bit values aligned
        out.append(fh.read(BLOCK))
    return out


def _trailing_zeros(fh: BinaryIO, size: int) -> int:
    count, end = 0, size
    while end > 0:
        start = max(0, end - BLOCK)
        fh.seek(start)
        block = fh.read(end - start)
        stripped = block.rstrip(b"\0")
        count += len(block) - len(stripped)
        if stripped:
            break
        end = start
    return count


def _only_byte(fh: BinaryIO, value: int) -> bool:
    fh.seek(0)
    while chunk := fh.read(1 << 20):
        if chunk.strip(bytes([value])):
            return False
    return True


def profile(fh: BinaryIO, f: FileEntry) -> Profile:
    data = b"".join(_blocks(fh, f.bytes))
    counts = np.bincount(np.frombuffer(data, dtype=np.uint8), minlength=256)
    shares = counts[counts > 0] / len(data)
    blank = None
    if len(shares) == 1 and _only_byte(fh, int(np.argmax(counts))):
        blank = int(np.argmax(counts))
    spread = clipped = None
    if f.bytes % 2 == 0 and len(data) >= 2:
        values = np.frombuffer(data[: len(data) // 2 * 2], dtype="<i2")
        spread = float(values.astype(np.float64).std())
        clipped = float(np.mean((values == 32767) | (values == -32768)))
    return Profile(
        path=f.path, blank_byte=blank, zero_share=float(counts[0] / len(data)),
        entropy=float(-(shares * np.log2(shares)).sum()), spread16=spread, clipped16=clipped,
        padding=_trailing_zeros(fh, f.bytes) if blank is None else 0,
    )


def _digest(ctx: FilesContext, f: FileEntry) -> str:
    assert ctx.store is not None
    h = hashlib.blake2b()
    with ctx.store.open(f.path) as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _robust(values: list[float], floor: float) -> tuple[float, float]:
    arr = np.asarray(values, dtype=float)
    median = float(np.median(arr))
    return median, max(1.4826 * float(np.median(np.abs(arr - median))), floor)


@register
class FileContentDetector(Detector):
    name = "file_content"
    scope = "files"
    description = "Byte-identical copies, blank files, files padded with zeros and files whose content differs " \
                  "sharply from the rest of their folder."

    def skip_reason(self, ctx: FilesContext) -> str | None:
        return None if ctx.store is not None else "the files are not available to open"

    def run(self, ctx: FilesContext) -> list[Issue]:
        issues = self._duplicates(ctx)
        profiles = self._profiles(ctx)
        blank = [p for p in profiles if p.blank_byte is not None]
        n = len(ctx.files)
        if blank:
            issues.append(self.issue(
                "files.blank_content", f"{plural(len(blank), 'file')} with no data in it",
                severity=Severity.CRITICAL, category=Category.COMPLETENESS,
                description=f"{plural(len(blank), 'file')} {'consists' if len(blank) == 1 else 'consist'} of one "
                "byte value repeated, such as all zeros.",
                why="These files have the right name and often the right size, but the recording or copy failed. "
                "A model learns from them as if they were real silence or an empty scene.",
                suggestion="Record or copy these files again, or delete them.",
                affected_fraction=len(blank) / n,
                examples=[f"{p.path}: every byte is {p.blank_byte:#04x}" for p in blank[:10]],
                details={"files": [p.path for p in blank[:500]]},
            ))
        live = [p for p in profiles if p.blank_byte is None]
        padded, odd, settings = self._compare(ctx, live)
        if padded:
            issues.append(self.issue(
                "files.zero_padded", f"{plural(len(padded), 'file')} ending in a long run of zeros",
                severity=Severity.WARNING, category=Category.COMPLETENESS, confidence=Confidence.SUSPECTED,
                description=f"{plural(len(padded), 'file')} {'ends' if len(padded) == 1 else 'end'} with a block of "
                "zero bytes that the other files in the folder do not have.",
                why="A recording or copy that stopped early is often filled up to the expected size with zeros. The "
                "file passes a size check, but part of it holds no data.",
                suggestion="Open the end of these files. If the recording was cut short, record or copy it again.",
                affected_fraction=len(padded) / n, examples=[text for _, text in padded[:10]],
                details={"files": [p for p, _ in padded[:500]]},
            ))
        if odd:
            issues.append(self.issue(
                "files.content_outliers", f"{plural(len(odd), 'file')} whose content differs from the rest",
                severity=Severity.WARNING, category=Category.VALIDITY, confidence=Confidence.SUSPECTED,
                description=f"Compared byte by byte with the other files of their folder, {plural(len(odd), 'file')} "
                f"{'looks' if len(odd) == 1 else 'look'} very different.",
                why="A file that differs this much was often recorded with other settings (gain, a saturated "
                "receiver, the sensor off), belongs to another dataset, or is damaged. A model trained on it "
                "learns from data unlike the rest.",
                suggestion="Look at these files next to a normal one. Remove or relabel them if they do not "
                "belong; keep them if the difference is real (for example a deliberate baseline recording).",
                affected_fraction=len(odd) / n, examples=[text for _, text in odd[:10]],
                details={"files": [p for p, _ in odd[:500]]},
            ))
        if settings:
            files = sum(count for _, count, _ in settings)
            issues.append(self.issue(
                "files.distinct_settings", f"{plural(len(settings), 'setting')} whose recordings all differ "
                "from the rest",
                severity=Severity.INFO, category=Category.VALIDITY, confidence=Confidence.SUSPECTED,
                description=f"Every recording of {plural(len(settings), 'setting')} differs from the other files in "
                "the same way, so the difference is in what was recorded, not in one damaged file.",
                why="This is expected for a baseline such as an empty scene or the sensor switched off. If it was "
                "not meant to differ, the whole setting was recorded with other parameters.",
                suggestion="Check that these settings were meant to differ. Keep them as their own class or "
                "condition rather than mixing them with the rest.",
                affected_fraction=files / n, examples=[text for _, _, text in settings[:10]],
            ))
        return issues

    # ---------------------------------------------------------------- duplicates
    def _duplicates(self, ctx: FilesContext) -> list[Issue]:
        assert ctx.store is not None
        candidates = [f for f in ctx.files if f.bytes > 0 and f.extension not in IMAGE_EXTENSIONS
                      and not _is_text_like(f)]
        by_size: dict[int, list[FileEntry]] = defaultdict(list)
        for f in candidates:
            by_size[f.bytes].append(f)
        quick: dict[tuple, list[FileEntry]] = defaultdict(list)
        for size, same in by_size.items():
            if len(same) < 2:
                continue
            for f in same:
                try:
                    quick[(size, self._quick_key(ctx, f))].append(f)
                except OSError:
                    continue
        groups: dict[str, list[FileEntry]] = defaultdict(list)
        for same in quick.values():
            if len(same) < 2:
                continue
            for f in same:
                try:
                    digest = _digest(ctx, f)
                except OSError:
                    continue
                groups[digest].append(f)
        def order(f: FileEntry) -> tuple:
            base, n = split_repeat(f.stem)
            return natural_key(f"{f.folder}/{base}"), n
        dupes = [sorted(g, key=order) for g in groups.values() if len(g) > 1]
        if not dupes:
            return []
        extra = sum(len(g) - 1 for g in dupes)
        # Identical files named as different settings mean at least one label is wrong.
        mislabelled = [g for g in dupes if len({split_repeat(f.stem)[0] for f in g}) > 1]
        return [self.issue(
            "files.duplicate_content", f"{plural(extra, 'file')} identical to another file",
            severity=Severity.CRITICAL if mislabelled else Severity.WARNING, category=Category.UNIQUENESS,
            description=f"{plural(len(dupes), 'group')} of files have exactly the same bytes"
            + (f"; in {plural(len(mislabelled), 'group')} the names say different settings" if mislabelled else "")
            + ".",
            why="A copy counts the same example twice, and a copy in the test data inflates the results. When "
            "the names say different settings, at least one file was saved under the wrong name, so its label "
            "is wrong. Two real recordings are never byte-for-byte equal.",
            suggestion="Keep one file of each group. Where the names differ, find the recording that is missing "
            "and record it again.",
            affected_fraction=extra / len(ctx.files),
            examples=[" = ".join(f.path for f in g[:3]) + (f" (+{len(g) - 3} more)" if len(g) > 3 else "")
                      for g in sorted(dupes, key=lambda g: g not in mislabelled)[:10]],
            details={"groups": [[f.path for f in g] for g in dupes[:200]]},
        )]

    @staticmethod
    def _quick_key(ctx: FilesContext, f: FileEntry) -> tuple:
        """Cheap fingerprint: the CRC a zip stores, or the first, middle and last blocks of the file."""
        assert ctx.store is not None
        crc = ctx.store.checksum(f.path)
        if crc is not None:
            return ("crc", crc)
        with ctx.store.open(f.path) as fh:
            parts = [fh.read(4096)]
            for offset in (f.bytes // 2, max(0, f.bytes - 4096)):
                fh.seek(offset)
                parts.append(fh.read(4096))
        return ("blocks", hashlib.blake2b(b"".join(parts)).hexdigest())

    # ---------------------------------------------------------------- profiles
    def _profiles(self, ctx: FilesContext) -> list[Profile]:
        assert ctx.store is not None
        files = [f for f in ctx.files if f.bytes > 0 and f.extension not in IMAGE_EXTENSIONS
                 and f.extension not in _PACKED and not _is_text_like(f)]
        if len(files) > MAX_PROFILED_FILES:
            step = len(files) / MAX_PROFILED_FILES
            files = [files[int(i * step)] for i in range(MAX_PROFILED_FILES)]
        out = []
        for f in files:
            try:
                with ctx.store.open(f.path) as fh:
                    head = fh.read(signatures.HEAD_BYTES)
                    if signatures.is_text(head) and f.bytes > 1 and len(set(head)) > 1:
                        continue  # text under another extension: the type check covers it
                    fh.seek(0)
                    out.append(profile(fh, f))
            except (OSError, ValueError):
                continue
        return out

    def _compare(self, ctx: FilesContext, profiles: list[Profile]
                 ) -> tuple[list[tuple[str, str]], list[tuple[str, str]], list[tuple[str, int, str]]]:
        sizes = {f.path: f for f in ctx.files}
        groups: dict[tuple[str, str], list[Profile]] = defaultdict(list)
        for p in profiles:
            f = sizes[p.path]
            groups[(pair_group(f.folder), f.extension)].append(p)
        padded: list[tuple[str, str]] = []
        odd: dict[str, list[str]] = {}
        settings: list[tuple[str, int, str]] = []
        for group in groups.values():
            shares = [p.padding / sizes[p.path].bytes for p in group]
            usual = float(np.median(shares)) if len(group) >= 3 else 0.0
            limit = PADDING_SHARE if len(group) >= 3 else PADDING_SHARE_ALONE
            for p, share in zip(group, shares, strict=True):
                if share >= limit and p.padding >= 4096 and usual < 0.01:
                    padded.append((p.path, f"{p.path}: last {human_bytes(p.padding)} are zeros "
                                   f"({share:.0%} of the file)"))
            # Recordings of one setting (x, x (2), x (3)) should resemble each other most of all.
            by_setting: dict[str, list[Profile]] = defaultdict(list)
            for p in group:
                by_setting[split_repeat(sizes[p.path].stem)[0].casefold()].append(p)
            for members in by_setting.values():
                for path, reasons in _within_setting(members).items():
                    odd.setdefault(path, []).extend(reasons)
            if len(group) < MIN_GROUP:
                continue
            found = _outliers(group)
            for members in by_setting.values():
                flagged = [p for p in members if p.path in found]
                if len(members) >= 2 and len(flagged) == len(members):
                    name = split_repeat(sizes[members[0].path].stem)[0]
                    settings.append((name, len(members), f"{name} ({plural(len(members), 'recording')}): "
                                     f"{found[members[0].path][0]}"))
                    for p in members:
                        found.pop(p.path)
            for path, reasons in found.items():
                have = odd.setdefault(path, [])
                kinds = {r.split(" ")[0] for r in have}
                have.extend(r for r in reasons if r.split(" ")[0] not in kinds)
        # A padded file looks unusual because of its zeros; it is reported once, as padded.
        padded_paths = {path for path, _ in padded}
        odd_list = [(path, f"{path}: {'; '.join(r)}") for path, r in sorted(odd.items()) if path not in padded_paths]
        return padded, odd_list, settings


def _ratio_text(ratio: float) -> str:
    return f"{ratio:.1f}× wider" if ratio > 1 else f"{1 / ratio:.1f}× narrower"


def _within_setting(members: list[Profile]) -> dict[str, list[str]]:
    """A recording far from the other recordings of its own setting: the clearest sign of a failed recording."""
    found: dict[str, list[str]] = defaultdict(list)
    if len(members) < 3:
        return found
    for p in members:
        others = [o for o in members if o is not p]
        spreads = [o.spread16 for o in others if o.spread16]
        # Only when the other recordings agree with each other, so one bad file never makes its good
        # siblings look wrong.
        if p.spread16 and spreads and max(spreads) <= 1.5 * min(spreads):
            ratio = p.spread16 / float(np.median(spreads))
            if ratio >= 2 or ratio <= 0.5:
                found[p.path].append(f"values (as 16-bit numbers) spread {_ratio_text(ratio)} than in the other "
                                     "recordings of the same setting")
        zeros = [o.zero_share for o in others]
        zero = float(np.median(zeros))
        if abs(p.zero_share - zero) >= 0.2 and max(zeros) - min(zeros) <= 0.1:
            found[p.path].append(f"{p.zero_share:.0%} zero bytes, against {zero:.0%} in the other recordings "
                                 "of the same setting")
    return found


def _outliers(group: list[Profile]) -> dict[str, list[str]]:
    """Files far from the rest of their folder, by robust z-score and a difference that matters."""
    found: dict[str, list[str]] = defaultdict(list)
    zero_mid, zero_scale = _robust([p.zero_share for p in group], 0.01)
    ent_mid, ent_scale = _robust([p.entropy for p in group], 0.05)
    for p in group:
        if abs(p.zero_share - zero_mid) >= 0.2 and abs(p.zero_share - zero_mid) / zero_scale >= OUTLIER_Z:
            found[p.path].append(f"{p.zero_share:.0%} zero bytes (usual {zero_mid:.0%})")
        if abs(p.entropy - ent_mid) >= 1.0 and abs(p.entropy - ent_mid) / ent_scale >= OUTLIER_Z:
            found[p.path].append(f"{'much less' if p.entropy < ent_mid else 'much more'} varied bytes "
                                 f"({p.entropy:.1f} bits per byte, usual {ent_mid:.1f})")
    spreads = [p for p in group if p.spread16]
    if len(spreads) >= MIN_GROUP:
        logs = [math.log(p.spread16) for p in spreads]  # type: ignore[arg-type]
        mid, scale = _robust(logs, 0.02)
        for p, value in zip(spreads, logs, strict=True):
            if abs(value - mid) >= math.log(2) and abs(value - mid) / scale >= OUTLIER_Z:
                found[p.path].append(f"values (as 16-bit numbers) spread {_ratio_text(math.exp(value - mid))} "
                                     "than usual")
        clip_mid, clip_scale = _robust([p.clipped16 or 0.0 for p in spreads], 1e-5)
        for p in spreads:
            c = p.clipped16 or 0.0
            if c >= 0.001 and c >= 10 * clip_mid and (c - clip_mid) / clip_scale >= OUTLIER_Z:
                found[p.path].append(f"{c:.1%} of values at the 16-bit limit, which suggests saturation "
                                     f"(usual {clip_mid:.2%})")
    return found
