#!/usr/bin/env python3
"""Top-level runner script delegating to `rrsi_exp.cli:main`."""

from __future__ import annotations

from pathlib import Path
import sys

# Ensure `src/` is on sys.path even if invoked outside editable venv
_SRC_DIR = Path(__file__).resolve().parent / "src"
if str(_SRC_DIR) not in sys.path:
  sys.path.insert(0, str(_SRC_DIR))

from rrsi_exp.cli import main  # pylint: disable=wrong-import-position


if __name__ == "__main__":
  raise SystemExit(main())
