#!/usr/bin/env python3
"""High-level script for YAML-driven water-pipe vibration data generation.

Examples
--------
python generate_dataset.py --config examples/dataset.yaml --output datasets/run_001
"""
from __future__ import annotations

import sys
from pathlib import Path

# Make the source layout directly runnable from a fresh checkout.  Installed
# use is equivalent: ``waterpipe-vibration --config ... --output ...``.
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from waterpipe_vibration.cli import main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main())
