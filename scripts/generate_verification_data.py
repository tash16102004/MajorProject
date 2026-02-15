#!/usr/bin/env python3
"""
Generate verification dataset: GSM8K questions, multiple temperatures, label correct/incorrect.
Output: JSONL. Use --dry_run for 10 examples.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.verification_data import generate_verification_dataset, main

if __name__ == "__main__":
    main()
