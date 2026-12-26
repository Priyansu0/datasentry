"""How a dataset's file names are built: repeated recordings, name parts and their combinations.

Names like ``F59.5 2Tx (3).bin`` encode settings (``F59.5``, ``2Tx``) and a repeat
number (``(3)``). Reading them that way lets DataSentry notice a setting that was
never recorded, a recording missing from one setting, or a part spelled
differently in a few files, without any knowledge of the domain.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from itertools import product
from math import prod

_REPEAT = re.compile(r"^(?P<base>.+?) ?\((?P<n>\d{1,3})\)$")
_SPLIT = re.compile(r"[\s_,;]+")
MIN_NAMES = 6
MAX_COMBINATIONS = 10_000
GRID_COVERAGE = 0.75


def split_repeat(stem: str) -> tuple[str, int]:
    """'F65 1Tx (3)' -> ('F65 1Tx', 3); a name without a number in brackets is repeat 1."""
    m = _REPEAT.match(stem)
    return (m["base"], int(m["n"])) if m else (stem, 1)


def tokens(base: str) -> list[str]:
    """The parts of a name, split at spaces, underscores, commas and semicolons."""
    return [t for t in _SPLIT.split(base) if t]


def token_key(token: str) -> str:
    """Spelling-insensitive form of a name part: '1Tx', '1tx' and '1-TX' are the same part."""
    return re.sub(r"[^0-9a-z.]", "", token.casefold())


def repeats_are_intended(stems: list[str]) -> bool:
    """True when '(2)', '(3)' ... number repeated recordings rather than accidental copies.

    Accidental copies are scattered; repeated recordings follow a plan: many settings
    have them, and they count up from the unnumbered file (x, x (2), x (3)).
    """
    by_base: dict[str, set[int]] = defaultdict(set)
    for stem in stems:
        base, n = split_repeat(stem)
        by_base[base].add(n)
    marked = [ns for ns in by_base.values() if len(ns) > 1 or 1 not in ns]
    if len(marked) < 3 or len(marked) * 2 < len(by_base):
        return False
    # Planned repeats count up from the unnumbered file: x, x (2), x (3) ...; how many varies by setting.
    counted = sum(1 for ns in marked if ns == set(range(1, max(ns) + 1)))
    return counted / len(marked) >= 0.8


@dataclass
class Spelling:
    """A name part written differently in a few files."""

    variant: str
    usual: str
    variant_names: list[str]
    usual_count: int


@dataclass
class NamePlan:
    """What the names of one group of files say about how the dataset was recorded."""

    names: int
    repeats_intended: bool = False
    usual_repeats: int = 1
    #: (base, repeat numbers present, repeat numbers expected)
    uneven_repeats: list[tuple[str, list[int], list[int]]] = field(default_factory=list)
    #: The values of each name part that varies, in order: [['F10', 'F30', ...], ['1Tx', '2Tx']]
    factors: list[list[str]] = field(default_factory=list)
    combinations: int = 0
    #: Combinations of name parts with no files, as names: ['F64.45 2Tx']
    missing: list[str] = field(default_factory=list)
    spellings: list[Spelling] = field(default_factory=list)


def analyse(stems: list[str]) -> NamePlan:
    """Read the naming plan of a set of file names (stems, without extension)."""
    stems = sorted(set(stems))
    plan = NamePlan(names=len(stems))
    plan.spellings = _spellings(stems)
    if len(stems) < MIN_NAMES:
        return plan
    plan.repeats_intended = repeats_are_intended(stems)
    # Group by spelling-insensitive name, so 'F65 2TX' and 'F65 2Tx (2)' count as one setting
    # (the different spelling is reported on its own).
    by_base: dict[str, set[int]] = defaultdict(set)
    spelled: dict[str, Counter[str]] = defaultdict(Counter)
    for stem in stems:
        base, n = split_repeat(stem) if plan.repeats_intended else (stem, 1)
        key = " ".join(token_key(t) for t in tokens(base)) or base
        by_base[key].add(n)
        spelled[key][base] += 1
    shown = {key: names.most_common(1)[0][0] for key, names in spelled.items()}
    if plan.repeats_intended:
        sets = Counter(frozenset(ns) for ns in by_base.values())
        usual, count = sets.most_common(1)[0]
        plan.usual_repeats = len(usual)
        if len(usual) > 1 and count / len(by_base) >= 0.6:
            plan.uneven_repeats = [
                (shown[key], sorted(ns), sorted(usual)) for key, ns in sorted(by_base.items()) if ns != usual
            ]
    _grid(plan, list(shown.values()))
    return plan


def _spellings(stems: list[str]) -> list[Spelling]:
    seen: dict[str, Counter[str]] = defaultdict(Counter)
    names: dict[str, list[str]] = defaultdict(list)
    for stem in stems:
        for t in set(tokens(split_repeat(stem)[0])):
            key = token_key(t)
            if len(key) >= 2 and any(c.isalpha() for c in key):
                seen[key][t] += 1
                names[t].append(stem)
    found = []
    for spellings in seen.values():
        if len(spellings) < 2:
            continue
        (usual, top), *rest = spellings.most_common()
        for variant, count in rest:
            if count * 2 <= top:
                found.append(Spelling(variant, usual, names[variant], top))
    return sorted(found, key=lambda s: (-len(s.variant_names), s.variant))


def _grid(plan: NamePlan, bases: list[str]) -> None:
    """Find the name parts that vary together, and the combinations of them with no files."""
    by_length: dict[int, list[list[str]]] = defaultdict(list)
    for base in bases:
        by_length[len(tokens(base))].append(tokens(base))
    length, names = max(by_length.items(), key=lambda kv: len(kv[1]))
    if length < 2 or len(names) < MIN_NAMES or len(names) * 2 < len(bases):
        return
    spelled = [Counter[str]() for _ in range(length)]
    for parts in names:
        for i, t in enumerate(parts):
            spelled[i][t] += 1
    keys = [[token_key(t) for t in parts] for parts in names]
    values = [sorted({k[i] for k in keys}) for i in range(length)]
    if any(len(v) == len(names) for v in values):
        return  # a part unique to every file is an identifier, so the names are not a plan of settings
    varying = [i for i, v in enumerate(values) if len(v) > 1]
    expected = prod(len(values[i]) for i in varying)
    present = {tuple(k[i] for i in varying) for k in keys}
    if len(varying) < 2 or expected > MAX_COMBINATIONS or len(present) / expected < GRID_COVERAGE:
        return
    display = {}
    for counter in spelled:
        for t, _ in counter.most_common()[::-1]:
            display[token_key(t)] = t
    constant = {i: values[i][0] for i in range(length) if i not in varying}
    plan.factors = [[display[v] for v in _natural(values[i])] for i in varying]
    plan.combinations = expected
    for combo in product(*(_natural(values[i]) for i in varying)):
        if combo in present:
            continue
        chosen = dict(zip(varying, combo, strict=True))
        plan.missing.append(" ".join(display[chosen.get(i, constant.get(i, ""))] for i in range(length)))


def _natural(values: list[str]) -> list[str]:
    def key(v: str) -> tuple:
        m = re.match(r"^([a-z]*)(\d+(?:\.\d+)?)", v)
        return (m[1], float(m[2]), v) if m else (v, 0.0, v)
    return sorted(values, key=key)
