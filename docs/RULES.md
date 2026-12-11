# RULES — how we work

## Git workflow
- `main` is protected. Nobody pushes to it. Everything goes through a pull request (PR).
- One task = one branch = one PR. Branch name: `<type>/<task-id>-<short-name>`
  - types: `feature`, `fix`, `docs`, `test`, `refactor`, `chore`
  - example: `feature/B2-avm-importer`
- Start every branch from an up-to-date `main`.
- The maintainer (Soban) reviews and merges. Merge method: **merge commit** (keeps all small commits).
- Review comments are fixed with NEW commits on the same branch. Do not force push.

## Commits (we want MANY small commits)
- Commit after every small step: one function, one test, one rename, one doc change.
- Rule of thumb: a commit changes less than about 100 lines and does ONE thing.
- Message format: `<type>(<module>): <what>` in present tense, max 72 characters.
  - `feat(calibration): add CalibrationFile dataclass`
  - `test(calibration): add round-trip save/load test`
  - `fix(io): handle missing frame in image sequence`
- Never one giant commit at the end. Never commit broken code to a branch you are about to push
  (tests should pass at the push).

## Code
- Python 3.10 or newer. Type hints on all public functions. Format and lint with `ruff`.
- One responsibility per file. Files stay under about 300 lines; split when bigger.
- No magic numbers: put them in a config or a named constant with a comment and unit (meters, pixels).
- All distances in the code are in **meters**, angles in **radians** unless the name says otherwise
  (`angle_deg`). Image coordinates are `(x, y)` = (column, row).
- No global state. Pass things in as arguments.
- Do not hard-code the dataset, the car, or the number of cameras anywhere except in
  importers, profiles and presets.
- Log with the `logging` module, not `print`, except in command-line tools.

## Comments and docs
- Each file: a short header comment (what it is for).
- Each function: docstring with purpose, parameters, return value and WHY.
- Explain non-obvious math in plain words next to the code.
- Keep the module spec's "Status and next task" up to date in every PR.

## Tests
- Every function with logic gets a test in `tests/` mirroring the source path.
- Use small synthetic data in tests (a few pixels, a fake calibration). Tests must not need the dataset.
- Anything that needs the real dataset is a script in `scripts/` and is documented, not a unit test.

## Pull requests
- Use the PR template. Keep PRs small (one task). Title: `[<task-id>] <short title>`.
- The PR description includes "Explanation in simple words" and "What to say in the viva".

## Data and secrets
- Never commit datasets, videos, renders, model weights, keys or passwords.
- Dataset license: academic use only. Cite it in the report.

## Machines
- Soban's laptop has 4 GB RAM: use `--dev` (low-resolution, every Nth frame, one camera at a time).
- Heavy runs (4 streams plus detection, Blender renders, final demo) happen on the 16 GB laptop.
- Never make the code require a GPU. A GPU, when present, is only a speed-up.
