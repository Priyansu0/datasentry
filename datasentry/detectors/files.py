"""Checks on the files of a multi-file dataset: sizes, numbering and names."""

from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np

from .._utils import human_bytes, plural
from ..io import signatures
from ..io.filenames import (
    NumberedName,
    copy_of,
    name_shape,
    natural_key,
    pair_group,
    parse_numbered,
    ranges,
)
from ..io.loader import IMAGE_EXTENSIONS, FileEntry, canonical_split
from ..io.naming import repeats_are_intended, split_repeat
from ..models import Category, Confidence, Issue, Severity
from .base import Detector, FilesContext, register

MIN_FILES = 5
AUTO_RATIO = 4.0
AUTO_IQR = 3.0
# A folder whose files mostly have one exact size holds fixed-length records (raw captures,
# arrays of one shape, clips of one length); any other size there is a damaged or wrong file.
SAME_SIZE_SHARE = 0.8
MAX_SNIFFED_FILES = 200_000


def _split_count(small: int, large: int, prefix: str = "") -> str:
    """'2 smaller, 1 larger', leaving out a side that is zero."""
    parts = [f"{small:,} {prefix}{'small' if prefix else 'smaller'}" if small else "",
             f"{large:,} {prefix}{'large' if prefix else 'larger'}" if large else ""]
    return ", ".join(p for p in parts if p)


def _share(size: int, usual: int) -> str:
    """'71.5% of that', 'under 0.1% of that', '2.3× that'."""
    ratio = size / usual
    if ratio >= 1:
        return f"{ratio:.2f}× that"
    return "under 0.1% of that" if ratio < 0.001 else f"{ratio:.1%} of that"


def _by_folder(files: list[FileEntry]) -> dict[tuple[str, str], list[FileEntry]]:
    groups: dict[tuple[str, str], list[FileEntry]] = defaultdict(list)
    for f in files:
        groups[(f.folder, f.extension)].append(f)
    return groups


@register
class FileReadDetector(Detector):
    name = "file_integrity"
    scope = "files"
    description = "Data files in a folder or zip that cannot be read."

    def run(self, ctx: FilesContext) -> list[Issue]:
        bad = getattr(ctx.dataset, "unreadable", [])
        if not bad:
            return []
        n = len(ctx.files)
        return [self.issue(
            "files.unreadable", f"{plural(len(bad), 'file')} cannot be read",
            severity=Severity.CRITICAL, category=Category.VALIDITY,
            description=f"{plural(len(bad), 'data file')} could not be opened and "
            f"{'was' if len(bad) == 1 else 'were'} left out of every other check.",
            why="A training job stops at these files, or skips them and trains on less data than you think.",
            suggestion="Export or download these files again.",
            affected_fraction=len(bad) / n, examples=bad[:10], details={"files": bad[:500]},
        )]


@register
class FileSizeDetector(Detector):
    name = "file_sizes"
    scope = "files"
    description = "Files much smaller or larger than the others in the same folder."

    def run(self, ctx: FilesContext) -> list[Issue]:
        strict = ctx.config.thresholds.file_size_ratio
        odd: list[tuple[FileEntry, float]] = []
        checked = 0
        wrong_size: list[tuple[FileEntry, int]] = []
        fixed_groups = 0
        for group in _by_folder([f for f in ctx.files if f.bytes > 0]).values():
            if len(group) < (3 if strict else MIN_FILES):
                continue
            usual, count = Counter(f.bytes for f in group).most_common(1)[0]
            # Tables vary in size with their content; their rows are checked separately.
            if not group[0].is_table and count >= MIN_FILES - 1 and count / len(group) >= SAME_SIZE_SHARE:
                fixed_groups += 1
                wrong_size += [(f, usual) for f in group if f.bytes != usual]
                continue
            checked += len(group)
            logs = np.log([f.bytes for f in group])
            q1, median, q3 = np.percentile(logs, [25, 50, 75])
            limit = np.log(strict or AUTO_RATIO)
            last = max(group, key=lambda f: natural_key(f.stem))
            for f, value in zip(group, logs, strict=True):
                if abs(value - median) <= limit:
                    continue
                if not strict and q1 - AUTO_IQR * (q3 - q1) <= value <= q3 + AUTO_IQR * (q3 - q1):
                    continue
                if f is last and f.is_table and value < median:
                    continue  # the last part of an export is normally shorter
                odd.append((f, float(np.exp(median))))
        issues = [self._wrong_size(wrong_size, fixed_groups, len(ctx.files))] if wrong_size else []
        if not odd:
            return issues
        odd.sort(key=lambda x: -abs(np.log(x[0].bytes / x[1])))
        small = sum(1 for f, m in odd if f.bytes < m)
        rule = (f"more than {strict:g}× away from" if strict else "far outside the usual range around")
        return issues + [self.issue(
            "files.size_outliers", f"{plural(len(odd), 'file')} with an unusual size",
            severity=Severity.WARNING, category=Category.CONSISTENCY,
            confidence=Confidence.CONFIRMED if strict else Confidence.SUSPECTED,
            description=f"{plural(len(odd), 'file')} ({_split_count(small, len(odd) - small, 'too ')}) "
            f"{'is' if len(odd) == 1 else 'are'} {rule} the typical size of files in the same folder.",
            why="A file much smaller than its neighbours is often a cut-off download or export; a much larger "
            "one may be the wrong file, and makes training batches uneven in memory and time.",
            suggestion="Open these files and compare them with a normal one; download or export them again if "
            "they are incomplete.",
            affected_fraction=len(odd) / checked,
            examples=[f"{f.path}: {human_bytes(f.bytes)} (typical {human_bytes(m)})" for f, m in odd[:10]],
            details={"files": [f.path for f, _ in odd[:500]]},
        )]

    def _wrong_size(self, wrong: list[tuple[FileEntry, int]], groups: int, n: int) -> Issue:
        wrong.sort(key=lambda x: natural_key(x[0].path))
        small = sum(1 for f, usual in wrong if f.bytes < usual)
        raw = any(not f.is_data for f, _ in wrong)
        where = "the same folder" if groups == 1 else "their folder"
        return self.issue(
            "files.size_mismatch", f"{plural(len(wrong), 'file')} not the size of the others",
            severity=Severity.CRITICAL if raw else Severity.WARNING, category=Category.VALIDITY,
            description=f"Most files in {where} have exactly the same size, but {plural(len(wrong), 'file')} "
            f"({_split_count(small, len(wrong) - small)}) {'does' if len(wrong) == 1 else 'do'} not.",
            why="Files of one fixed length (raw captures, arrays of one shape, clips of one duration) that "
            "differ in size were usually cut off while recording, copying or downloading, or hold a different "
            "configuration. Reading them into the expected shape fails or silently mixes up the data.",
            suggestion="Record, copy or download these files again, or check whether they were made with "
            "different settings and belong in a separate dataset.",
            affected_fraction=len(wrong) / n,
            examples=[f"{f.path}: {f.bytes:,} bytes (others: {usual:,} bytes, {_share(f.bytes, usual)})"
                      for f, usual in wrong[:10]],
            details={"files": [f.path for f, _ in wrong[:500]],
                     "expected_bytes": {f.path: usual for f, usual in wrong[:500]}},
        )


def _without_split(folder: str) -> str:
    parts = [p for p in folder.split("/") if p]
    if parts and canonical_split(parts[0]):
        parts = parts[1:]
    return "/".join(parts)


def _merge_shared_counters(folders: dict[str, dict[int, str]]) -> list[tuple[str, dict[int, str]]]:
    """Join folders that share one counter.

    1.jpg-100.jpg divided over train/ and test/ (or cat/ and dog/) is one complete
    sequence, not two with holes. Folders share a counter when their numbers do not overlap.
    """
    def join(groups: dict[str, list[dict[int, str]]]) -> dict[str, list[dict[int, str]]]:
        out: dict[str, list[dict[int, str]]] = {}
        for key, members in groups.items():
            union: dict[int, str] = {}
            for m in members:
                union.update(m)
            out[key] = [union] if len(union) == sum(map(len, members)) else members
        return out

    by_class: dict[str, list[dict[int, str]]] = defaultdict(list)
    for folder, numbers in folders.items():
        by_class[_without_split(folder)].append(numbers)
    joined = join(by_class)
    everything = join({"": [m for members in joined.values() for m in members]})[""]
    if len(everything) == 1:
        return [("", everything[0])]
    return [(key, m) for key, members in joined.items() for m in members]


@register
class FileNamesDetector(Detector):
    name = "file_names"
    scope = "files"
    description = "Gaps and repeats in numbered files, numbers that sort wrongly, mixed naming, leftover copies."

    def run(self, ctx: FilesContext) -> list[Issue]:
        n = len(ctx.files)
        issues: list[Issue] = []
        stems = {(f.folder, f.extension, f.stem) for f in ctx.files}
        # 'F65 1Tx (2)', 'F65 1Tx (3)' next to 'F65 1Tx' in every setting are planned repeat recordings.
        by_folder: dict[str, list[str]] = defaultdict(list)
        for f in ctx.files:
            by_folder[f.folder].append(f.stem)
        planned = {folder for folder, names in by_folder.items() if repeats_are_intended(names)}
        copies, files = [], []
        for f in ctx.files:
            original = copy_of(f.stem)
            is_copy = original is not None and f.folder not in planned and (f.folder, f.extension, original) in stems
            (copies if is_copy else files).append(f)
        if copies:
            issues.append(self.issue(
                "files.leftover_copies", f"{plural(len(copies), 'file')} named like a copy of another file",
                severity=Severity.WARNING, category=Category.UNIQUENESS, confidence=Confidence.SUSPECTED,
                description=f"{plural(len(copies), 'file')} {'has' if len(copies) == 1 else 'have'} a name such as "
                "'photo (1)' or 'photo - Copy' next to the original file.",
                why="These usually come from downloading or pasting twice, so the same example is used twice.",
                suggestion="Compare each with its original and delete it if the content is the same.",
                affected_fraction=len(copies) / n, examples=[f.path for f in copies[:10]],
            ))

        # (extension, prefix, suffix) -> folder -> files
        sequences: dict[tuple[str, str, str], dict[str, list[tuple[NumberedName, FileEntry]]]] = (
            defaultdict(lambda: defaultdict(list)))
        for f in files:
            if f.folder in planned and split_repeat(f.stem)[1] > 1:
                continue  # repeat recordings are counted by the uneven-repeats check
            parsed = parse_numbered(f.stem)
            if parsed:
                sequences[(f.extension, parsed.prefix, parsed.suffix)][f.folder].append((parsed, f))

        missing_total, missing_text = 0, []
        repeated: list[str] = []
        unordered: list[str] = []
        # Companion files (12.bin and 12.json) share one counter, so a gap is a number missing from all of them;
        # a number that only lacks some of its companions is reported as a missing partner instead.
        counters: dict[tuple[str, str], dict[str, dict[int, str]]] = defaultdict(lambda: defaultdict(dict))
        extensions: dict[tuple[str, str], set[str]] = defaultdict(set)
        for (ext, prefix, suffix), folders in sequences.items():
            for folder, members in folders.items():
                by_number: dict[int, list[FileEntry]] = defaultdict(list)
                for parsed, f in members:
                    by_number[parsed.number].append(f)
                    counters[(prefix, suffix)][folder].setdefault(parsed.number, f.path)
                extensions[(prefix, suffix)].add(ext)
                repeated += [" and ".join(f.path for f in same) for same in by_number.values() if len(same) > 1]
                members.sort(key=lambda m: m[0].number)
                for (a, fa), (b, fb) in zip(members, members[1:], strict=False):
                    if len(members) >= MIN_FILES and a.number < b.number and fa.stem > fb.stem:
                        unordered.append(f"{fb.path} is sorted before {fa.path}")
                        break
        for (prefix, suffix), numbered in counters.items():
            for where, numbers in _merge_shared_counters(numbered):
                low, high = min(numbers), max(numbers)
                span = high - low + 1
                # Mostly empty ranges are IDs, not counters.
                if len(numbers) < MIN_FILES or len(numbers) / span < 0.5 or len(numbers) == span:
                    continue
                missing = [i for i in range(low, high + 1) if i not in numbers]
                missing_total += len(missing)
                label = f"{prefix}#{suffix}{'/'.join(sorted(extensions[(prefix, suffix)]))}"
                missing_text.append(f"{where + '/' if where else ''}{label}: {ranges(missing)} "
                                    f"(numbers run from {low} to {high})")
        if missing_total:
            issues.append(self.issue(
                "files.sequence_gaps", f"{plural(missing_total, 'number')} missing from numbered files",
                severity=Severity.WARNING, category=Category.COMPLETENESS, confidence=Confidence.SUSPECTED,
                description=f"The files are numbered, but {plural(missing_total, 'number')} in the sequence "
                f"{'has' if missing_total == 1 else 'have'} no file.",
                why="Gaps often mean files were lost while copying, exporting or zipping. For video frames and "
                "time series, a gap also breaks the order the model learns from.",
                suggestion="Look for the missing files at the source. If they were removed on purpose, "
                "`datasentry rename` can write a copy numbered without gaps.",
                affected_fraction=missing_total / (n + missing_total), examples=missing_text[:10],
            ))
        if repeated:
            issues.append(self.issue(
                "files.repeated_numbers", f"{plural(len(repeated), 'number')} used by more than one file",
                severity=Severity.WARNING, category=Category.CONSISTENCY,
                description="Some files in the same folder have the same number written differently, "
                "for example img_1 and img_001.",
                why="Tools that read the number treat them as the same item, so one replaces the other.",
                suggestion="Check whether they are the same example, then give each file its own number.",
                affected_fraction=len(repeated) / n, examples=repeated[:10],
            ))
        if unordered:
            issues.append(self.issue(
                "files.unpadded_numbers", "Numbered files do not sort in number order",
                severity=Severity.INFO, category=Category.CONSISTENCY,
                description="The numbers have no leading zeros, so an alphabetical listing puts 10 before 2.",
                why="Most training code lists files alphabetically. The order is then wrong for frames and time "
                "series, and files paired by position can be matched incorrectly.",
                suggestion="Use the same number of digits everywhere (0002, 0010). `datasentry rename` does this "
                "in a copy of the dataset.",
                examples=unordered[:10],
            ))

        mixed: list[str] = []
        for group in _by_folder(files).values():
            if len(group) < 10:
                continue
            shapes = Counter(name_shape(f.stem) for f in group)
            shape, common = shapes.most_common(1)[0]
            if "#" in shape and 0.8 <= common / len(group) < 1:
                mixed += [f"{f.path} (most are named {shape}{f.extension})"
                          for f in group if name_shape(f.stem) != shape]
        if mixed:
            issues.append(self.issue(
                "files.mixed_names", f"{plural(len(mixed), 'file')} not named like the others",
                severity=Severity.INFO, category=Category.CONSISTENCY, confidence=Confidence.SUSPECTED,
                description=f"Most files in the folder share one naming pattern, but {len(mixed):,} "
                f"{'does' if len(mixed) == 1 else 'do'} not.",
                why="A file with a different name often comes from another source or was added by mistake, and "
                "scripts that match file names will skip it.",
                suggestion="Check that these files belong here, then rename them to match.",
                affected_fraction=len(mixed) / n, examples=mixed[:10],
            ))
        return issues


def _companion_gaps(files: list[FileEntry]) -> list[str]:
    """Files whose usual partner (12.bin with 12.json, images/12.jpg with labels/12.txt) is missing."""
    by_group: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    for f in files:
        by_group[pair_group(f.folder)][f.stem].add(f.extension)
    missing: list[str] = []
    for group, stems in by_group.items():
        if len(stems) < MIN_FILES:
            continue
        counts = Counter(ext for exts in stems.values() for ext in exts)
        paired = {ext for ext, c in counts.items() if c / len(stems) >= SAME_SIZE_SHARE}
        if len(paired) < 2:
            continue
        for stem, exts in sorted(stems.items(), key=lambda kv: natural_key(kv[0])):
            if not exts & paired:
                continue
            lacking = sorted(paired - exts)
            if lacking:
                prefix = f"{group}/" if group else ""
                missing.append(f"{prefix}{stem}: no {' or '.join(lacking)} file "
                               f"(has {', '.join(sorted(exts & paired))})")
    return missing


_DOC_NAMES = ("readme", "license", "licence", "changelog", "citation", "notice")


def _is_documentation(f: FileEntry) -> bool:
    return f.extension in (".md", ".rst") or f.stem.lower().startswith(_DOC_NAMES)


@register
class FileTypeDetector(Detector):
    name = "file_types"
    scope = "files"
    description = "Empty files, content that does not match the extension, stray file types, missing partner files."

    def skip_reason(self, ctx: FilesContext) -> str | None:
        return None if ctx.store is not None else "the files are not available to open"

    def run(self, ctx: FilesContext) -> list[Issue]:
        assert ctx.store is not None
        n = len(ctx.files)
        issues: list[Issue] = []
        bad_tables = {u.split(": ", 1)[0] for u in getattr(ctx.dataset, "unreadable", [])}

        # Tables and images that are empty already fail to read and are reported by their own checks.
        empty = [f for f in ctx.files if f.bytes == 0 and not f.is_data]
        if empty:
            issues.append(self.issue(
                "files.empty", f"{plural(len(empty), 'empty file')}",
                severity=Severity.CRITICAL, category=Category.COMPLETENESS,
                description=f"{plural(len(empty), 'file')} {'has' if len(empty) == 1 else 'have'} a size of 0 bytes.",
                why="An empty file holds no example. Loaders either stop with an error or skip it, and the "
                "data it should contain is missing.",
                suggestion="Record, copy or download these files again, or delete them.",
                affected_fraction=len(empty) / n, examples=[f.path for f in empty[:10]],
                details={"files": [f.path for f in empty[:500]]},
            ))

        wrong: list[tuple[FileEntry, str, str]] = []
        for f in ctx.files[:MAX_SNIFFED_FILES]:
            if f.bytes == 0 or f.path in bad_tables:
                continue
            try:
                head = ctx.store.read_head(f.path, signatures.HEAD_BYTES)
            except OSError:
                continue
            found = signatures.problem(f.extension, head)
            if found:
                wrong.append((f, *found))
        if wrong:
            serious = [w for w in wrong if w[2] in ("HTML page", "unknown data", "binary data", "text")
                       or not (w[0].extension in IMAGE_EXTENSIONS and w[2].endswith("image"))]
            kinds = Counter(w[2] for w in wrong)
            issues.append(self.issue(
                "files.wrong_content", f"{plural(len(wrong), 'file')} whose content does not match the extension",
                severity=Severity.CRITICAL if serious else Severity.WARNING, category=Category.VALIDITY,
                description=f"{plural(len(wrong), 'file')} {'is' if len(wrong) == 1 else 'are'} named as one format "
                f"but {'contains' if len(wrong) == 1 else 'contain'} another (" + ", ".join(f"{c:,} {k}" for k, c in kinds.most_common(4)) + ").",
                why="Loaders that pick a reader from the extension fail on these files. A web page saved under a "
                "data name usually means a download failed and saved the error page instead.",
                suggestion="Download or export these files again. If the content is right, give them the "
                "matching extension.",
                affected_fraction=len(wrong) / n,
                examples=[f"{f.path} {what}" for f, what, _ in wrong[:10]],
                details={"files": [f.path for f, _, _ in wrong[:500]]},
            ))

        stray: list[str] = []
        by_folder: dict[str, list[FileEntry]] = defaultdict(list)
        for f in ctx.files:
            by_folder[f.folder].append(f)
        for folder, group in by_folder.items():
            if len(group) < 10:
                continue
            main, count = Counter(f.extension for f in group).most_common(1)[0]
            if count / len(group) < 0.9:
                continue
            main_stems = {f.stem for f in group if f.extension == main}
            for f in group:
                if f.extension != main and f.stem not in main_stems and not _is_documentation(f):
                    stray.append(f"{f.path} (the other {count:,} files in {folder or 'the top folder'} are "
                                 f"{main or 'files without an extension'})")
        if stray:
            issues.append(self.issue(
                "files.unexpected_types", f"{plural(len(stray), 'file')} of a type not seen elsewhere in its folder",
                severity=Severity.INFO, category=Category.CONSISTENCY, confidence=Confidence.SUSPECTED,
                description=f"Almost every file in the folder has one type, but {plural(len(stray), 'file')} "
                f"{'has' if len(stray) == 1 else 'have'} another.",
                why="Training code that reads every file in a folder fails on a file it cannot open, and one that "
                "filters by extension silently leaves it out.",
                suggestion="Move notes, settings and exports out of the data folders, or convert the file to the "
                "folder's format.",
                affected_fraction=len(stray) / n, examples=stray[:10],
            ))

        missing = _companion_gaps(ctx.files)
        if missing:
            issues.append(self.issue(
                "files.missing_partner", f"{plural(len(missing), 'file')} without the file that usually goes with it",
                severity=Severity.WARNING, category=Category.COMPLETENESS,
                description="Most items come as a set of files with the same name (for example a recording and "
                f"its settings, or an image and its label), but {plural(len(missing), 'item')} "
                f"{'is' if len(missing) == 1 else 'are'} missing one.",
                why="Training code that loads the pair fails on these items or drops them, and an image without "
                "its label is sometimes treated as having no objects at all.",
                suggestion="Find the missing files at the source, or remove the incomplete items.",
                affected_fraction=len(missing) / n, examples=missing[:10],
            ))
        return issues
