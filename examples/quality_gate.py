"""Stop a training script when the data is not good enough.

``report.check()`` raises :class:`datasentry.QualityGateError` when the gate fails,
so a bad dataset never reaches the model.
"""

import sys
from pathlib import Path

import datasentry

DATA = Path(__file__).parent / "data"

for name in ["flowers.csv", "customers.csv"]:
    report = datasentry.inspect(DATA / name)
    result = report.evaluate_gate(min_score=80, fail_on=["critical"])
    status = "PASS" if result.passed else "FAIL"
    print(f"{status}  {name}: score {report.score}")
    for reason in result.reasons:
        print(f"      - {reason}")

# In a real pipeline, let the exception stop the run:
try:
    datasentry.inspect(DATA / "loans").check(fail_on=["critical"], include_suspected=False)
except datasentry.QualityGateError as err:
    print(f"\nTraining stopped: {err}")
    sys.exit(1)
