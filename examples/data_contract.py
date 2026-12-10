"""Record what good data looks like, then catch broken batches before they reach a model.

Run this in a scheduled job or CI step: it exits with status 1 when the new data
breaks the contract.
"""

import sys
from pathlib import Path

import datasentry

DATA = Path(__file__).parent / "data"

# Once, from data you trust:
datasentry.create_baseline(DATA / "customers.csv", target="churned").save("customers.baseline.json")

# For every new batch:
report = datasentry.inspect(DATA / "customers_v2.csv", baseline="customers.baseline.json")
for issue in report.issues:
    if issue.detector == "contract":
        print(f"[{issue.severity.value:8}] {issue.title}")

result = report.evaluate_gate(fail_on=["critical"])
print("\nPASS" if result.passed else f"\nFAIL: {'; '.join(result.reasons)}")
sys.exit(0 if result.passed else 1)
