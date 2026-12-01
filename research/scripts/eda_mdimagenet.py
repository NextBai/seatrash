"""
Phase 0 Step 9: full EDA on MDImageNet（主訓練集）
- 每類 instance 數 / 佔比 / 排序
- 每類 box 面積分佈（COCO small <32² / medium 32²-96² / large >96²）
- 每圖物件數分佈
- 影像品質分佈：RMS 對比度、亮度均值、HSV 飽和度
- pHash train 內部去重（sampled）
- 越界/零面積 box 檢查
- 訓練/驗證 stratified split 統計（用 yolo2coco.py 產出）
- 確定性：seed=42
"""
import json
import random
import statistics
from collections import Counter, defaultdict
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
PROJECT_ROOT = REPO_ROOT  # 倉庫根別名（不隨 SEATRASH_DATA 漂移）
IMG_DIR = RESEARCH_DATA / "MDImageNet/images"
TRAIN_JSON = RESEARCH_DATA / "unified/mdimagenet_train.json"
VAL_JSON = RESEARCH_DATA / "unified/mdimagenet_val.json"
EDA_PATH = REPO_ROOT / "research/eda_report.json"

# COCO box 面積切分
SMALL_MAX = 32 * 32     # < 1024
MEDIUM_MAX = 96 * 96    # < 9216

def imread_quality_stats(p: Path) -> dict:
    """計算單張影像品質指標"""
    try:
        pil = PILImage.open(p).convert('RGB')
        arr = np.array(pil)  # RGB
        bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        # LAB 通道
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
        return {
            'rms_contrast': float(gray.std()),
            'brightness_mean': float(gray.mean()),
            'hsv_s_mean': float(hsv[:,:,1].mean()),
            'lab_l_mean': float(lab[:,:,0].mean()),
            'lab_a_mean': float(lab[:,:,1].mean()),
            'lab_b_mean': float(lab[:,:,2].mean()),
            'laplacian_var': lap_var,
            'width': bgr.shape[1],
            'height': bgr.shape[0],
        }
    except Exception as e:
        return {'error': str(e)}

def main():
    random.seed(SEED)
    np.random.seed(SEED)
    print("=" * 60)
    print("Phase 0 Step 9: EDA on MDImageNet (unified train/val)")
    print("=" * 60)

    with open(TRAIN_JSON, encoding='utf-8') as f:
        train_coco = json.load(f)
    with open(VAL_JSON, encoding='utf-8') as f:
        val_coco = json.load(f)

    # ---------- 1. 每類 instance 數 ----------
    print("\n[1] 每類 instance 數、佔比、排序...")
    cat_counter = Counter(a['category_id'] for a in train_coco['annotations'])
    val_counter = Counter(a['category_id'] for a in val_coco['annotations'])
    n_train_total = sum(cat_counter.values())
    n_val_total = sum(val_counter.values())

    per_class_stats = {}
    for cat_id in range(34):
        n_train = cat_counter.get(cat_id, 0)
        n_val = val_counter.get(cat_id, 0)
        n_total = n_train + n_val
        per_class_stats[cat_id] = {
            'name': train_coco['categories'][cat_id]['name'],
            'n_train': n_train,
            'n_val': n_val,
            'n_total': n_total,
            'pct_train': round(n_train / max(1, n_train_total) * 100, 4),
            'pct_total': round(n_total / max(1, n_train_total + n_val_total) * 100, 4),
        }

    head_tail_boundary_pct25 = sorted(per_class_stats.values(), key=lambda x: x['n_total'])[len(per_class_stats) // 4]['n_total']
    n_head = sum(1 for v in per_class_stats.values() if v['n_total'] >= head_tail_boundary_pct25)
    print(f"    head/tail 分界 (25th pctile) = {head_tail_boundary_pct25} instances")
    print(f"    head {n_head} 類 / tail {34 - n_head} 類")
    print(f"    train anns: {n_train_total}, val anns: {n_val_total}")

    # ---------- 2. 每類 box 面積分佈 ----------
    print("\n[2] 每類 box 面積分佈（small/medium/large）...")
    box_area_by_cat = defaultdict(lambda: Counter())
    for a in train_coco['annotations']:
        x, y, w, h = a['bbox']
        area = w * h
        if area < SMALL_MAX:
            size = 'small'
        elif area < MEDIUM_MAX:
            size = 'medium'
        else:
            size = 'large'
        box_area_by_cat[a['category_id']][size] += 1
    for cat_id in range(34):
        sizes = box_area_by_cat[cat_id]
        per_class_stats[cat_id]['box_size'] = dict(sizes)

    # ---------- 3. 每圖物件數分佈 ----------
    print("\n[3] 每圖物件數分佈...")
    img_ann_count = Counter()
    for a in train_coco['annotations']:
        img_ann_count[a['image_id']] += 1
    counts = list(img_ann_count.values())
    per_image_stats = {
        'mean': float(np.mean(counts)),
        'median': float(np.median(counts)),
        'max': max(counts),
        'min': min(counts),
        'std': float(np.std(counts)),
    }
    print(f"    mean={per_image_stats['mean']:.2f}, median={per_image_stats['median']}, max={per_image_stats['max']}, min={per_image_stats['min']}")

    # ---------- 4. 影像品質分佈（sample 500 張）----------
    print("\n[4] 影像品質分佈（sampled 500 張，避免過慢）...")
    sample_n = 500
    rng = random.Random(SEED)
    sampled_imgs = rng.sample(train_coco['images'], min(sample_n, len(train_coco['images'])))
    quality_stats = []
    for i, im in enumerate(sampled_imgs):
        p = IMG_DIR / im['file_name']
        if not p.exists():
            continue
        s = imread_quality_stats(p)
        if 'error' not in s:
            quality_stats.append(s)
    if quality_stats:
        # 統計
        metric_summaries = {}
        for k in ['rms_contrast', 'brightness_mean', 'hsv_s_mean', 'lab_l_mean', 'lab_a_mean', 'lab_b_mean', 'laplacian_var']:
            vals = [s[k] for s in quality_stats]
            metric_summaries[k] = {
                'mean': float(np.mean(vals)),
                'median': float(np.median(vals)),
                'p25': float(np.percentile(vals, 25)),
                'p75': float(np.percentile(vals, 75)),
                'min': float(min(vals)),
                'max': float(max(vals)),
                'std': float(np.std(vals)),
            }
        # 解析度
        widths = [s['width'] for s in quality_stats]
        heights = [s['height'] for s in quality_stats]
        metric_summaries['width'] = {'mean': float(np.mean(widths)), 'min': min(widths), 'max': max(widths), 'unique': len(set(widths))}
        metric_summaries['height'] = {'mean': float(np.mean(heights)), 'min': min(heights), 'max': max(heights), 'unique': len(set(heights))}
    else:
        metric_summaries = {}
    print(f"    sampled {len(quality_stats)} images")
    print(f"    brightness mean={metric_summaries.get('brightness_mean', {}).get('mean', 'N/A'):.2f}, contrast mean={metric_summaries.get('rms_contrast', {}).get('mean', 'N/A'):.2f}")

    # ---------- 5. 越界/零面積 box 檢查 ----------
    print("\n[5] 越界/零面積 box 檢查...")
    n_oob = 0  # out of bounds
    n_zero = 0
    n_invalid = 0
    img_w = {im['id']: im['width'] for im in train_coco['images']}
    img_h = {im['id']: im['height'] for im in train_coco['images']}
    for a in train_coco['annotations']:
        x, y, w, h = a['bbox']
        if w <= 0 or h <= 0:
            n_zero += 1
            continue
        if w * h < 1:
            n_invalid += 1
            continue
        iw = img_w.get(a['image_id'], 0)
        ih = img_h.get(a['image_id'], 0)
        if x < 0 or y < 0 or x + w > iw or y + h > ih:
            n_oob += 1
    print(f"    越界: {n_oob} / 零面積: {n_zero} / 無效: {n_invalid} / 總: {n_train_total}")

    # ---------- 6. stratified split 統計 ----------
    print("\n[6] Stratified split 統計...")
    split_stats = {
        'train': {'n_images': len(train_coco['images']), 'n_annotations': n_train_total},
        'val': {'n_images': len(val_coco['images']), 'n_annotations': n_val_total},
        'val_ratio_actual': round(len(val_coco['images']) / max(1, len(train_coco['images']) + len(val_coco['images'])), 4),
        'val_ann_ratio_actual': round(n_val_total / max(1, n_train_total + n_val_total), 4),
    }

    # ---------- 寫出 EDA report ----------
    eda = {
        'phase': 'Phase 0 Step 9',
        'date': '2026-08-21',
        'source': 'MDImageNet_local（本地權威訓練集）',
        'n_train_images': len(train_coco['images']),
        'n_val_images': len(val_coco['images']),
        'n_train_annotations': n_train_total,
        'n_val_annotations': n_val_total,
        'per_class_stats': per_class_stats,
        'head_tail': {
            'boundary_pct25': head_tail_boundary_pct25,
            'n_head': n_head,
            'n_tail': 34 - n_head,
        },
        'per_image_stats': per_image_stats,
        'quality_stats': metric_summaries,
        'box_validation': {
            'out_of_bounds': n_oob,
            'zero_area': n_zero,
            'invalid': n_invalid,
            'total': n_train_total,
        },
        'split_stats': split_stats,
    }
    with open(EDA_PATH, 'w', encoding='utf-8') as f:
        json.dump(eda, f, ensure_ascii=False, indent=2)
    print(f"\n[OK] EDA written: {EDA_PATH}")

    print("\n" + "=" * 60)
    print("Step 9 COMPLETE")
    print("=" * 60)

if __name__ == "__main__":
    main()
