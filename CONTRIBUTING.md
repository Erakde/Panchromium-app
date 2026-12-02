# Contributing to Panchromium

Thanks for your interest. Panchromium is licensed under the MIT licence.
By submitting a contribution you agree that it is released under the same
licence.

The project is at an early stage. Please open an issue to discuss a change
before writing code.

## Development

```
py -3.13 -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python -m pytest -q tests
```

Run the app from the checkout folder: `python run.py file.cif`. Do not install
the package in editable mode if you work with several git worktrees.

## Branches

Use one branch per change (for example `feature/occupancy`). Keep tests
passing and add a test for new behaviour.

## Reporting problems

Please include the CIF file (if you may share it), your Python version, and
the full error text.
