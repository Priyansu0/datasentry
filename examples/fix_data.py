"""Clean a messy table automatically and keep a script of every change."""

from pathlib import Path

import datasentry

DATA = Path(__file__).parent / "data"

result = datasentry.fix(DATA / "customers.csv", target="churned")
print(result.summary())

result.save("customers.clean.csv", script="customers.clean.py")
print("\nWrote customers.clean.csv and customers.clean.py. Review the script and commit it.")
