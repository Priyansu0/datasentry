"""Inspect a dataset from Python and look at what DataSentry found.

Run ``python examples/generate_datasets.py`` first to create the sample data.
"""

from pathlib import Path

import datasentry

DATA = Path(__file__).parent / "data"

report = datasentry.inspect(DATA / "customers.csv", target="churned")

print(report.summary())
print(f"\nScore: {report.score} ({report.grade})")

# Confirmed findings are facts about the data; suspected ones need a human look.
for issue in report.issues:
    print(f"[{issue.severity.value:8}] [{issue.confidence.value:9}] {issue.title}")
    if issue.fix_code:
        print(f"    fix: {issue.fix_code.splitlines()[0]}")

# Per-column statistics live on the profile.
income = report.splits[0].column("income")
print(f"\nincome: {income.kind}, {income.missing_fraction:.1%} missing")

# Export.
report.to_html("customers_report.html")
report.to_json("customers_report.json")
print("\nWrote customers_report.html and customers_report.json")
