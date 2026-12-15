# Contributing

## How changes get in
- `main` only changes through pull requests (branch protection is on). One topic per PR, on a branch such as `train/<date>-<topic>`.
- The model package (this repository: `v2/core`, `v2/engine`, `live/`, `tag/`, `flash/`, `e2e/`, `mac/`, `tests/`) is maintained by one
  team, which reviews and merges every PR. Outside contributions are welcome the same way.
- A PR says what it changes and why, how it was tested (numbers), and whether default behaviour changes. New behaviour comes behind a
  switch that is off by default; it becomes the default only after replay / benchmark results and a canary.

## Checks before a merge
- `python3 -m pytest -q live/tests v2/tests`
- Turn-taking equivalence (`v2/tests/equiv_turn.py`, see its header): with every new switch off, every decision is unchanged.
- Protocol check against a running engine: `python3 v2/tests/protocol/gwerr_test.py PORT`.
- Changes to conversation behaviour: replay and benchmark numbers in the PR.

## Releases
Deployments and the published packages use version tags of this repository, never a branch or an edited copy.
