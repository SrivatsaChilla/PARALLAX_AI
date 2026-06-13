"""Ensure the repo root is importable so tests can `import first_agent` etc.

pytest adds the directory containing this conftest.py to sys.path, which makes
the top-level modules importable no matter how pytest is invoked (bare `pytest`
in CI does not add the cwd the way `python -m pytest` does).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
