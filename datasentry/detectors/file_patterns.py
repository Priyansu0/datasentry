"""Checks on what file names say about how a dataset was recorded.

Names such as ``F59.5 2Tx (3).bin`` combine settings and a repeat number. These
checks find settings combinations with no files, settings with fewer recordings than
the rest, name parts spelled differently, names that clash on Windows and macOS, and
characters that break scripts.
"""

from __future__ import annotations

from collections import defaultdict

from .._utils import plural
from ..io.filenames import pair_group
from ..io.loader import FileEntry
from ..io.naming import NamePlan, analyse
from ..models import Category, Confidence, Issue, Severity
from .base import Detector, FilesContext, register

# Characters that need quoting in a shell, break CSV file lists or are not allowed on Windows.
AWKWARD = {",": "comma", ";": "semicolon", '"': "quote", "'": "apostrophe", "#": "#", "%": "%", "&": "&",
           "*": "*", "?": "?", "<": "<", ">": ">", "|": "|", "\\": "backslash", ":": "colon", "$": "$",
           "!": "!", "`": "backtick"}


def _groups(files: list[FileEntry]) -> dict[str, list[FileEntry]]:
    groups: dict[str, list[FileEntry]] = defaultdict(list)
    for f in files:
        groups[pair_group(f.folder)].append(f)
    return groups


def _where(group: str) -> str:
    return f"{group}/" if group else ""


def _list(values: list[str], limit: int = 6) -> str:
    shown = ", ".join(values[:limit])
    return shown + (f" and {len(values) - limit} more" if len(values) > limit else "")


def _ordinal(i: int) -> str:
    return ["first", "second", "third", "fourth", "fifth"][i] if i < 5 else f"part {i + 1}"


@register
class FilePatternDetector(Detector):
    name = "file_patterns"
    scope = "files"
    description = ("Settings combinations with no files, uneven repeat recordings, name parts spelled differently, "
                   "names that clash on Windows and macOS, characters that break scripts.")

    def run(self, ctx: FilesContext) -> list[Issue]:
        n = len(ctx.files)
        issues: list[Issue] = []
        missing: list[str] = []
        missing_count = 0
        grids: list[str] = []
        uneven: list[str] = []
        uneven_files = 0
        spelling: list[str] = []
        spelling_files = 0
        for group, files in _groups(ctx.files).items():
            stem_files: dict[str, list[FileEntry]] = defaultdict(list)
            for f in files:
                stem_files[f.stem].append(f)
            plan = analyse(list(stem_files))
            if plan.missing:
                missing_count += len(plan.missing)
                grids.append(self._grid_text(group, plan))
                each = (f" (the others have {plan.usual_repeats} recordings each)" if plan.usual_repeats > 1
                        else "")
                missing += [f"{_where(group)}{name}: no files{each}" for name in plan.missing]
            for base, present, expected in plan.uneven_repeats:
                lacking = [i for i in expected if i not in present]
                extra = [i for i in present if i not in expected]
                parts = []
                if lacking:
                    parts.append("no " + ", ".join(self._repeat_name(base, i) for i in lacking))
                if extra:
                    parts.append("extra " + ", ".join(self._repeat_name(base, i) for i in extra))
                uneven.append(f"{_where(group)}{base}: {len(present)} of {len(expected)} recordings "
                              f"({'; '.join(parts)})")
                uneven_files += len(lacking) + len(extra)
            for s in plan.spellings:
                affected = [f for stem in s.variant_names for f in stem_files[stem]]
                spelling_files += len(affected)
                spelling.append(f"'{s.variant}' in {plural(len(affected), 'file')}, e.g. "
                                f"{affected[0].path} (written '{s.usual}' in {plural(s.usual_count, 'other name')})")

        if missing:
            issues.append(self.issue(
                "files.missing_combinations", f"{plural(missing_count, 'combination')} of name parts without files",
                severity=Severity.WARNING, category=Category.COMPLETENESS, confidence=Confidence.SUSPECTED,
                description=" ".join(grids),
                why="A model trained on this data never sees that combination, and comparisons between settings "
                "are unbalanced. Usually a recording was skipped, lost while copying or saved under another name.",
                suggestion="Record or find the missing combination. If it was left out on purpose, note that in the "
                "dataset's documentation.",
                affected_fraction=missing_count / (missing_count + n), examples=missing[:10],
                details={"missing": missing[:500]},
            ))
        if uneven:
            issues.append(self.issue(
                "files.uneven_repeats", f"{plural(len(uneven), 'setting')} with a different number of recordings",
                severity=Severity.WARNING, category=Category.COMPLETENESS, confidence=Confidence.SUSPECTED,
                description="Most settings were recorded the same number of times (names ending in (2), (3) ...), "
                f"but {plural(len(uneven), 'setting')} {'has' if len(uneven) == 1 else 'have'} fewer or more.",
                why="Settings with fewer recordings carry less weight in training and their test results are less "
                "reliable; a missing recording was often lost while copying.",
                suggestion="Record the missing repeats or find them at the source, or use the same number of "
                "recordings for every setting.",
                affected_fraction=min(1.0, uneven_files / n), examples=uneven[:10],
            ))
        if spelling:
            issues.append(self.issue(
                "files.inconsistent_spelling", f"{plural(spelling_files, 'file')} with a name part spelled differently",
                severity=Severity.WARNING, category=Category.CONSISTENCY,
                description="A part of the file names is written one way in most files but differently (other "
                "capital letters or punctuation) in a few.",
                why="Scripts that pick files or read labels from the name treat '1tx' and '1Tx' as different "
                "settings, so these files are skipped or given a label of their own.",
                suggestion="Rename these files to use the usual spelling.",
                affected_fraction=spelling_files / n, examples=spelling[:10],
            ))
        issues += self._clashes(ctx.files)
        awkward = self._awkward(ctx)
        if awkward:
            issues.append(awkward)
        return issues

    @staticmethod
    def _repeat_name(base: str, i: int) -> str:
        return f"'{base}'" if i == 1 else f"'{base} ({i})'"

    @staticmethod
    def _grid_text(group: str, plan: NamePlan) -> str:
        parts = [f"{len(values)} {'values' if i == 0 else ''} of the {_ordinal(i)} part ({_list(values, 4)})"
                 .replace("  ", " ") for i, values in enumerate(plan.factors)]
        joined = parts[0] + "".join((" and " if i == len(parts) - 1 else ", ") + p
                                    for i, p in enumerate(parts[1:], start=1))
        found = plan.combinations - len(plan.missing)
        where = f"In {group}/, the" if group else "The"
        return (f"{where} file names combine {joined}. {found:,} of these {plan.combinations:,} combinations "
                f"have files; {len(plan.missing):,} {'has' if len(plan.missing) == 1 else 'have'} none.")

    def _clashes(self, files: list[FileEntry]) -> list[Issue]:
        by_key: dict[str, list[str]] = defaultdict(list)
        for f in files:
            by_key[f.path.casefold()].append(f.path)
        clashes = [paths for paths in by_key.values() if len(paths) > 1]
        if not clashes:
            return []
        extra = sum(len(p) - 1 for p in clashes)
        return [self.issue(
            "files.case_clash", f"{plural(extra, 'file name')} that differ only in capital letters",
            severity=Severity.WARNING, category=Category.UNIQUENESS,
            description=f"{plural(len(clashes), 'group')} of files have names that differ only in capital letters.",
            why="Windows and macOS treat these names as the same file, so unpacking the data there keeps only one "
            "of them and the others are lost without a warning.",
            suggestion="Give each file a name that differs in more than capital letters.",
            affected_fraction=extra / len(files), examples=[" and ".join(p) for p in clashes[:10]],
        )]

    def _awkward(self, ctx: FilesContext) -> Issue | None:
        found: dict[str, set[str]] = {}
        wrapper = getattr(ctx.dataset, "wrapper", "")
        bad_wrapper = False
        for i, part in enumerate(wrapper.split("/") if wrapper else []):
            kinds = _awkward_kinds(part)
            if kinds:
                found["/".join(wrapper.split("/")[:i + 1]) + "/"] = kinds
                bad_wrapper = True
        affected = 0
        for f in ctx.files:
            parts = f.path.split("/")
            bad = False
            for i, part in enumerate(parts):
                kinds = _awkward_kinds(part)
                if kinds:
                    name = "/".join(parts[:i + 1]) + ("/" if i < len(parts) - 1 else "")
                    found.setdefault(name, set()).update(kinds)
                    bad = True
            affected += bad or bad_wrapper
        if not found:
            return None
        return self.issue(
            "files.awkward_names", f"{plural(len(found), 'name')} with characters that break scripts",
            severity=Severity.INFO, category=Category.CONSISTENCY,
            description=f"{plural(len(found), 'file or folder name')} "
            f"{'contains' if len(found) == 1 else 'contain'} commas, semicolons, quotes or other characters "
            "that shells, CSV file lists or Windows treat specially.",
            why="Training scripts that build paths in a shell, split a list of files at commas or copy the data to "
            "Windows fail on these names or read the wrong file.",
            suggestion="Use letters, digits, '-', '_' and '.' in file and folder names.",
            affected_fraction=affected / len(ctx.files) if ctx.files else None,
            examples=[f"{name} ({', '.join(sorted(kinds))})" for name, kinds in list(found.items())[:10]],
        )


def _awkward_kinds(part: str) -> set[str]:
    kinds = {AWKWARD[c] for c in part if c in AWKWARD}
    if part != part.strip():
        kinds.add("space at the start or end")
    if "  " in part:
        kinds.add("double space")
    if any(ord(c) < 32 for c in part):
        kinds.add("control character")
    return kinds
