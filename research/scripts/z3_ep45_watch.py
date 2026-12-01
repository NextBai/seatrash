#!/usr/bin/env python3
"""Watch rfdetr_l_train_z3_v3.log until epoch 45 is reached, then report
5-epoch MA of mAP@0.5 (headline) + mAP@0.5:0.95 (reference).

Threshold logic (per directive 2026-08-20):
  - If mAP@0.5 5-ep MA > 0.67: tail has room, keep plan
  - If <= 0.67: down-revise endpoint to 0.66-0.68, Phase 3 distillation priority max, SAHI second
"""
import re
import sys
import time
from pathlib import Path

LOG = Path(__file__).resolve().parent.parent.parent / "logs" / "rfdetr_l_train_z3_v3.log"
TARGET_EP = 60  # watch until final epoch
POLL_SEC = 120  # 2 min

# Force unbuffered stdout (background tasks capture to file → block-buffered by default)
sys.stdout.reconfigure(line_buffering=True)

# Pattern: capture val/mAP_50_95, val/mAP_50, val/ema_mAP_50_95 from completion line
PAT = re.compile(
    r'Epoch (\d+):\s+100%\|.*?'
    r'val/mAP_50_95=([\d.]+),\s+val/mAP_50=([\d.]+),\s+val/ema_mAP_50_95=([\d.]+)'
)

def main():
    print(f"[ep45-watch] target epoch {TARGET_EP}, poll every {POLL_SEC}s, log: {LOG}")
    last_size = 0
    while True:
        if not LOG.exists():
            time.sleep(POLL_SEC)
            continue
        size = LOG.stat().st_size
        if size == last_size:
            time.sleep(POLL_SEC)
            continue
        last_size = size
        content = LOG.read_text(encoding='utf-8', errors='ignore')
        matches = PAT.findall(content)
        # Dedup by epoch
        seen = {}
        for ep, m5095, m50, ema in matches:
            seen[int(ep)] = (float(m50), float(m5095), float(ema))
        rows = sorted(seen.items())
        if not rows:
            time.sleep(POLL_SEC)
            continue
        latest_ep = rows[-1][0]
        if latest_ep < TARGET_EP:
            if latest_ep % 5 == 0 or latest_ep >= TARGET_EP - 3:
                print(f"[ep45-watch] latest ep {latest_ep}/{TARGET_EP} (waiting)")
            time.sleep(POLL_SEC)
            continue
        # ep 45 reached (or passed)
        last5 = rows[-5:]
        ma50 = sum(r[1][0] for r in last5) / 5
        ma5095 = sum(r[1][1] for r in last5) / 5
        ema5095 = sum(r[1][2] for r in last5) / 5
        print()
        print(f"[ep45-watch] EPOCH {latest_ep} REACHED — 5-ep MA (ep{last5[0][0]}-ep{last5[-1][0]}):")
        print(f"  HEADLINE  mAP@0.5       = {ma50:.4f}")
        print(f"  REF       mAP@0.5:0.95  = {ma5095:.4f}")
        print(f"  REF       EMA 0.5:0.95  = {ema5095:.4f}")
        print()
        if ma50 > 0.67:
            verdict = "PASS (>0.67) — tail has room, KEEP PLAN"
        else:
            verdict = "FAIL (<=0.67) — DOWN-REVISE endpoint to 0.66-0.68; Phase 3 distillation priority MAX, SAHI second"
        print(f"  VERDICT: {verdict}")
        print()
        # Detail table
        print("  Per-epoch breakdown:")
        print(f"  {'epoch':>5} | {'mAP@0.5':>8} | {'mAP@0.5:0.95':>12} | {'EMA 0.5:0.95':>12}")
        print(f"  {'-'*5}-+-{'-'*8}-+-{'-'*12}-+-{'-'*12}")
        for ep, (m50, m5095, ema) in last5:
            print(f"  {ep:>5} | {m50:>8.4f} | {m5095:>12.4f} | {ema:>12.4f}")
        return 0

if __name__ == "__main__":
    sys.exit(main())
