"""Quality gates: pass/fail rules for CI pipelines and training scripts."""

from __future__ import annotations

from typing import Any

from ..config import GateConfig
from ..errors import ConfigError
from ..models import Confidence, GateResult, Report, Severity


def evaluate_gate(report: Report, gate: GateConfig | dict | None = None, **overrides: Any) -> GateResult:
    if gate is None:
        gate = GateConfig.model_validate(report.gate) if report.gate else GateConfig()
    elif isinstance(gate, dict):
        gate = GateConfig.model_validate(gate)
    if overrides:
        data = gate.model_dump()
        unknown = set(overrides) - set(data)
        if unknown:
            raise ConfigError(f"Unknown quality-gate option(s): {', '.join(sorted(unknown))}")
        data.update({k: v for k, v in overrides.items() if v is not None})
        gate = GateConfig.model_validate(data)

    reasons: list[str] = []
    if gate.min_score is not None and report.score < gate.min_score:
        reasons.append(f"score {report.score:.1f} is below the minimum {gate.min_score:g}")

    counted = [
        i for i in report.issues
        if gate.include_suspected or i.confidence == Confidence.CONFIRMED
    ]
    for sev in gate.fail_on:
        sev = Severity(sev)
        hits = [i for i in counted if i.severity == sev]
        if hits:
            reasons.append(
                f"{len(hits)} {sev.value} issue{'s' if len(hits) != 1 else ''} "
                f"(e.g. {hits[0].title})"
            )
    if gate.max_warnings is not None and len(report.warnings) > gate.max_warnings:
        reasons.append(f"{len(report.warnings)} warnings exceed the maximum of {gate.max_warnings}")
    if gate.max_missing_fraction is not None:
        for split in report.splits:
            if split.missing_fraction > gate.max_missing_fraction:
                reasons.append(
                    f"split '{split.name}' is {split.missing_fraction:.1%} missing "
                    f"(max {gate.max_missing_fraction:.1%})"
                )
    for pattern in gate.forbid:
        hits = [i for i in report.issues if i.matches(pattern)]
        if hits:
            reasons.append(f"forbidden issue '{pattern}' found: {hits[0].title}")

    return GateResult(passed=not reasons, reasons=reasons, score=report.score, min_score=gate.min_score)
