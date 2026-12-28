#!/usr/bin/env python3
"""Compatibility wrapper for `ccbg gcp ...`."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ccbg.gcp import main

if __name__ == "__main__":
    raise SystemExit(main())
