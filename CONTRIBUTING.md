# Contributing to DataSentry

Thanks for helping! This guide gets you from clone to pull request.

## Development setup

```bash
git clone https://github.com/Priyansu0/datasentry.git
cd datasentry
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
python examples/generate_datasets.py                  # sample data in examples/data/
pytest                                                # run the tests
ruff check .                                          # lint
```

Try your changes end to end:

```bash
datasentry inspect examples/data/customers.csv --open
```

## What to work on

- Issues labelled **good first issue** are small and well scoped.
- **New detectors** are the easiest high-impact contribution. See [docs/writing-detectors.md](docs/writing-detectors.md).
- Bug reports with a small dataset that reproduces the problem are gold.

For larger changes, please open an issue first so we can agree on the approach.

## Ground rules for detectors

1. **One detector, one concern.** Detectors must not depend on each other.
2. **Say how sure you are.** Use `Confidence.CONFIRMED` only for facts about the data. Anything that needs human judgement is `SUSPECTED`.
3. **Explain and suggest.** Every issue needs `description`, `why` and `suggestion`. Add `fix_code` when a one-liner fixes it.
4. **No false alarms on clean data.** Add a test showing the detector stays quiet on a realistic clean dataset.
5. **Scale.** Avoid row-by-row Python loops; use `ctx.sample()` for expensive work.
6. **Stable codes.** Issue codes (`missing.high`) are public API: users ignore them in config files. Don't rename them.

## Pull requests

- Add or update tests. Coverage must stay at or above 85% (CI enforces it).
- Run `ruff check .` and `pytest` before pushing.
- Add a line to `CHANGELOG.md` under *Unreleased*.
- Keep PRs focused; several small PRs are easier to review than one large one.

## Releasing (maintainers)

1. Update the version in `pyproject.toml` and `datasentry/__init__.py`, and move *Unreleased* notes in `CHANGELOG.md` under the new version.
2. Tag: `git tag v1.x.y && git push --tags`.
3. The `release` workflow builds and publishes to PyPI via trusted publishing.

## Code of conduct

By participating you agree to follow our [Code of Conduct](CODE_OF_CONDUCT.md).
