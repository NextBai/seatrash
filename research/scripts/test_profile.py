"""
Phase 0 Step 9.5: test_profile.json
- 對 2,092 張測試影像計算確定性統計（純自動化、零人工檢視）
- 解析度分佈、亮度/對比直方圖、LAB 色彩分佈、Laplacian 銳利度、長寬比
- 供探針 #1 臂 C 校準 selective_enhance 閾值使用
- 確定性：seed=42
"""
import json
import random
from collections import Counter
from pathlib import Path
import os

import cv2
import numpy as np
from PIL import Image as PILImage

# 路徑一律倉庫相對，並留環境變數覆寫點（說明見 docs/reproduction.md）
REPO_ROOT = Path(__file__).resolve().parents[2]

SEED = 42
DATA_ROOT = Path(os.environ.get("SEATRASH_DATA", str(REPO_ROOT / "data")))
RESEARCH_DATA = Path(os.environ.get(
    "SEATRASH_RESEARCH_DATA", str(REPO_ROOT / "research" / "data")))
TEST_DIR = DATA_ROOT / "test_dataset/prelim test set"
PROJECT_ROOT = REPO_ROOT  # 倉庫根別名（不隨 SEATRASH_DATA 漂移）
OUT_PATH = RESEARCH_DATA / "test_profile.json"

def imread_quality(p: Path) -> dict | None:
    try:
        pil = PILImage.open(p).convert('RGB')
        arr = np.array(pil)
        bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
        return {
            'width': bgr.shape[1],
            'height': bgr.shape[0],
            'rms_contrast': float(gray.std()),
            'brightness_mean': float(gray.mean()),
            'brightness_median': float(np.median(gray)),
            'hsv_s_mean': float(hsv[:,:,1].mean()),
            'hsv_v_mean': float(hsv[:,:,2].mean()),
            'lab_l_mean': float(lab[:,:,0].mean()),
            'lab_a_mean': float(lab[:,:,1].mean()),
            'lab_b_mean': float(lab[:,:,2].mean()),
            'laplacian_var': float(cv2.Laplacian(gray, cv2.CV_64F).var()),
        }
    except Exception as e:
        return None

def main():
    random.seed(SEED)
    np.random.seed(SEED)
    print("=" * 60)
    print("Phase 0 Step 9.5: test_profile.json (純自動化)")
    print("=" * 60)

    test_imgs = sorted(TEST_DIR.glob("*.jpg"))
    print(f"\n[1] 找到 {len(test_imgs)} 張測試影像")

    print("\n[2] 計算品質統計（全部 2,092 張）...")
    stats = []
    failed = 0
    for i, p in enumerate(test_imgs):
        s = imread_quality(p)
        if s is None:
            failed += 1
            continue
        stats.append(s)
    print(f"    成功 {len(stats)} / 失敗 {failed}")

    # ---------- 統計 ----------
    print("\n[3] 計算分佈統計...")
    summary = {
        'phase': 'Phase 0 Step 9.5',
        'date': '2026-08-21',
        'source': 'prelim test set (C5 純自動化，禁人工檢視)',
        'n_total': len(test_imgs),
        'n_analyzed': len(stats),
        'n_failed': failed,
        'seed': SEED,
    }

    # 解析度
    widths = [s['width'] for s in stats]
    heights = [s['height'] for s in stats]
    aspect_ratios = [s['width'] / s['height'] for s in stats]
    summary['resolution'] = {
        'width': {'min': min(widths), 'max': max(widths), 'mean': float(np.mean(widths)),
                  'median': float(np.median(widths)), 'unique': len(set(widths))},
        'height': {'min': min(heights), 'max': max(heights), 'mean': float(np.mean(heights)),
                   'median': float(np.median(heights)), 'unique': len(set(heights))},
        'aspect_ratio': {'min': min(aspect_ratios), 'max': max(aspect_ratios),
                          'mean': float(np.mean(aspect_ratios)), 'median': float(np.median(aspect_ratios))},
    }

    # 品質指標分佈
    for metric in ['rms_contrast', 'brightness_mean', 'brightness_median', 'hsv_s_mean', 'hsv_v_mean',
                   'lab_l_mean', 'lab_a_mean', 'lab_b_mean', 'laplacian_var']:
        vals = [s[metric] for s in stats]
        summary[metric] = {
            'min': float(min(vals)),
            'max': float(max(vals)),
            'mean': float(np.mean(vals)),
            'median': float(np.median(vals)),
            'p25': float(np.percentile(vals, 25)),
            'p75': float(np.percentile(vals, 75)),
            'std': float(np.std(vals)),
        }

    # 直方圖分桶（10 桶）
    def hist10(vals):
        lo, hi = min(vals), max(vals)
        if lo == hi:
            return [{'bin_start': lo, 'bin_end': hi, 'count': len(vals)}]
        bins = np.linspace(lo, hi, 11)
        counts, _ = np.histogram(vals, bins=bins)
        return [
            {'bin_start': float(bins[i]), 'bin_end': float(bins[i+1]), 'count': int(counts[i])}
            for i in range(10)
        ]

    summary['histograms'] = {
        'brightness_mean': hist10([s['brightness_mean'] for s in stats]),
        'rms_contrast': hist10([s['rms_contrast'] for s in stats]),
        'lab_l_mean': hist10([s['lab_l_mean'] for s in stats]),
        'laplacian_var': hist10([s['laplacian_var'] for s in stats]),
    }

    # 校準閾值（探針 #1 臂 C 用）：對照 EDA 的 train profile
    # selective_enhance.py 預設：contrast < 40 or brightness < 60 or brightness > 200
    # 探針 #1 臂 C 將以 test profile 的 p25/p75 校準
    summary['calibration_thresholds'] = {
        'contrast_p25_test': summary['rms_contrast']['p25'],
        'brightness_p25_test': summary['brightness_mean']['p25'],
        'brightness_p75_test': summary['brightness_mean']['p75'],
        'note': '探針 #1 臂 C 用上述 percentile 校準 selective_enhance 閾值；對照 EDA 中 train profile 同 metric',
    }

    with open(OUT_PATH, 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"\n[OK] {OUT_PATH}")
    print(f"\n=== 重點指標 ===")
    print(f"  brightness_mean: p25={summary['brightness_mean']['p25']:.1f}, median={summary['brightness_mean']['median']:.1f}, p75={summary['brightness_mean']['p75']:.1f}")
    print(f"  rms_contrast:    p25={summary['rms_contrast']['p25']:.1f}, median={summary['rms_contrast']['median']:.1f}, p75={summary['rms_contrast']['p75']:.1f}")
    print(f"  laplacian_var:   median={summary['laplacian_var']['median']:.2f}")
    print(f"  resolution:      {min(widths)}x{min(heights)} ~ {max(widths)}x{max(heights)}, median aspect={summary['resolution']['aspect_ratio']['median']:.3f}")

    print("\n" + "=" * 60)
    print("Step 9.5 COMPLETE")
    print("=" * 60)

if __name__ == "__main__":
    main()
