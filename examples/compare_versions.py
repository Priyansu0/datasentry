"""Compare two versions of a dataset: drift, schema changes and new or fixed issues."""

from pathlib import Path

import datasentry

DATA = Path(__file__).parent / "data"

diff = datasentry.compare(DATA / "customers.csv", DATA / "customers_v2.csv", target="churned")

print(f"Score: {diff.old_score} -> {diff.new_score} ({diff.score_delta:+.1f})")

print("\nDrifted columns:")
for drift in diff.drifted_columns:
    psi = f"PSI={drift.psi:.2f}" if drift.psi is not None else ""
    print(f"  {drift.column:16} {drift.drift:12} {psi}")

print("\nChanges:")
for change in diff.changes:
    print(f"  [{change.severity.value:8}] {change.title}")

print(f"\nNew issues:      {len(diff.new_issues)}")
print(f"Resolved issues: {len(diff.resolved_issues)}")

diff.to_html("customers_comparison.html")
print("\nWrote customers_comparison.html")
