#!/usr/bin/env python3
"""C3 test emit from T2 raw is permanently refused.

Public 0.6049345 (2026-08-31 upload) came from this script fusing
archive T2 dfine_preds.json (all label=30) at max_dets=300.

Do not write submission_C3_*.csv. Anchor remains F4:
  ensemble/outputs/f4_test_submission/submission_3src_wbf.csv
Safe contrast (F4 boxes, AF*0.7, top100):
  ensemble/outputs/f4_test_submission/submission_F4_af07_top100.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from night_push_combo import load_t2  # noqa: E402  (guard still imported so a caller hits it)


REFUSE = (
    "REFUSED: C3 emit from T2 raw is poisoned "
    "(dfine_preds.json all label=30 → public 0.6049). "
    "Do not write submission_C3_*.csv. "
    "Safe contrast: ensemble/outputs/f4_test_submission/submission_F4_af07_top100.csv. "
    "Anchor: ensemble/outputs/f4_test_submission/submission_3src_wbf.csv"
)


def main():
    print(REFUSE, flush=True)
    try:
        load_t2()
    except RuntimeError as e:
        raise SystemExit(f"{REFUSE}\n{e}") from e
    raise SystemExit(REFUSE)


if __name__ == "__main__":
    main()
