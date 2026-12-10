"""Write the sample datasets used in the docs and tutorials to examples/data/.

The generator lives in the package (datasentry.demo), so `datasentry demo`
works for anyone who installs DataSentry.
"""

from pathlib import Path

from datasentry.demo import generate

if __name__ == "__main__":
    generate(Path(__file__).parent / "data")
