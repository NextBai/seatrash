"""
Phase 0 Step 10+11: eval_map50.py
- pycocotools COCOeval，IoU=0.5，34 類 macro
- E4 四關自洽性：
  1. GT-as-Pred = 1.000
  2. 座標擾動 U(-0.3, +0.3)×(w,h) < 0.95
  3. label 全打亂 < 0.02（本賽瓶頸驗證）
  4. 空 predictions = 0 且不崩潰
- 確定性：seed=42
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

SEED = 42
PROJECT_ROOT = Path(__file__).resolve().parent
TARGET_CAT_IDS = list(range(34))

def macro_mAP50(gt_path: Path, dt_path: Path | list | dict | None, cat_ids: list = TARGET_CAT_IDS) -> tuple:
    """回傳 (macro mAP@0.5, per-class AP50 ndarray of 34)"""
    coco_gt = COCO(str(gt_path))
    if dt_path is None:
        return 0.0, np.full(34, np.nan)
    if isinstance(dt_path, Path):
        with open(dt_path, encoding='utf-8') as f:
            dt_data = json.load(f)
        if isinstance(dt_data, list):
            dt_anns = dt_data
        else:
            dt_anns = dt_data.get('annotations', [])
    elif isinstance(dt_path, list):
        dt_anns = dt_path
    elif isinstance(dt_path, dict):
        dt_anns = dt_path.get('annotations', [])
    else:
        raise TypeError(f"dt_path must be Path, list, or dict, got {type(dt_path)}")
    if not dt_anns:
        # empty predictions → 全部 AP50 = 0（不進入 COCOeval 避免崩潰）
        return 0.0, np.full(34, np.nan)
    coco_dt = coco_gt.loadRes(_to_result_format(dt_anns))
    ev = COCOeval(coco_gt, coco_dt, 'bbox')
    ev.params.iouThrs = [0.5]
    ev.params.catIds = cat_ids
    ev.params.maxDets = [1, 10, 100]
    ev.evaluate(); ev.accumulate()
    p = ev.eval['precision']
    ap50 = -np.ones(34)
    for k_idx, k in enumerate(cat_ids):
        pk = p[0, :, k_idx, 0, 2]
        valid = pk[pk > -1]
        ap50[k_idx] = valid.mean() if valid.size else np.nan
    macro = np.nanmean(ap50)
    return float(macro), ap50

def _to_result_format(anns: list) -> list:
    """將 GT anns 轉為 loadRes 接受的 result 格式：保留 image_id/category_id/bbox，
    移除 id，加入 score=1.0，移除 segmentation/iscrowd/area"""
    out = []
    for a in anns:
        out.append({
            'image_id': a['image_id'],
            'category_id': a['category_id'],
            'bbox': a['bbox'],
            'score': 1.0,
        })
    return out

def run_self_consistency_test(gt_path: Path) -> dict:
    """E4 四關自洽性"""
    rng = np.random.default_rng(SEED)
    with open(gt_path, encoding='utf-8') as f:
        gt = json.load(f)
    results = {}

    # 關 1：GT-as-Pred
    s_gt, _ = macro_mAP50(gt_path, gt_path)
    results['gt_as_pred'] = {
        'expected': 1.0, 'actual': s_gt,
        'pass': abs(s_gt - 1.0) < 1e-6,
        'note': '本賽瓶頸驗證前置：IoU 匹配 + 類別完全正確的最優情況',
    }

    # 關 2：座標擾動 U(-0.3, +0.3)×(w,h)
    pert = json.loads(json.dumps(gt))  # deep copy
    anns = pert['annotations']
    n = max(1, int(0.10 * len(anns)))
    idx = rng.choice(len(anns), size=n, replace=False)
    for i in idx:
        a = anns[i]
        x, y, w, h = a['bbox']
        dx = float(rng.uniform(-0.3, 0.3) * w)
        dy = float(rng.uniform(-0.3, 0.3) * h)
        a['bbox'][0] = max(0, x + dx)
        a['bbox'][1] = max(0, y + dy)
    s_pert, _ = macro_mAP50(gt_path, pert)
    results['coord_perturbed'] = {
        'before': s_gt, 'after': s_pert,
        'perturbation': 'U(-0.3, +0.3) × (w, h) for 10% boxes',
        'threshold_prior': 0.95,
        'pass': s_pert < 0.95,
        'note': '先驗閾值 < 0.95；實測值供後續校準（不在本關阻擋）',
    }

    # 關 3：label 全打亂
    shuf = json.loads(json.dumps(gt))
    anns = shuf['annotations']
    cats = [a['category_id'] for a in anns]
    rng.shuffle(cats)
    for a, c in zip(anns, cats):
        a['category_id'] = c
    s_shuf, _ = macro_mAP50(gt_path, shuf)
    results['label_shuffled'] = {
        'expected_max': 0.02, 'actual': s_shuf,
        'pass': s_shuf < 0.02,
        'note': '本賽瓶頸驗證：分類偏誤 > 定位誤差；不過則評估有根本缺陷',
    }

    # 關 4：空 predictions
    s_empty, per_class = macro_mAP50(gt_path, [])
    results['empty_pred'] = {
        'expected': 0.0, 'actual': s_empty,
        'pass': s_empty == 0.0,
        'per_class_nan_filtered': bool(np.all(np.isnan(per_class))),
        'note': '邊界穩健性',
    }

    return results

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gt', default=str(PROJECT_ROOT / "data/splits/val.json"))
    parser.add_argument('--dt', default=None, help='predictions COCO JSON；若不給則跑 self-consistency')
    parser.add_argument('--self-test', action='store_true', help='跑 E4 四關自洽性測試')
    parser.add_argument('--out', default=str(PROJECT_ROOT / "research/data/eval_report.json"))
    args = parser.parse_args()

    if args.self_test or args.dt is None:
        print("=" * 60)
        print("Phase 0 Step 11: E4 四關自洽性測試")
        print("=" * 60)
        results = run_self_consistency_test(Path(args.gt))
        for k, v in results.items():
            print(f"\n[{k}]")
            for kk, vv in v.items():
                if kk == 'note':
                    print(f"  note: {vv}")
                else:
                    print(f"  {kk}: {vv}")
        all_pass = all(v.get('pass', False) for v in results.values())
        print(f"\n{'[OK] ALL FOUR TESTS PASS' if all_pass else '[FAIL] some tests failed'}")
        # 寫出報告
        with open(args.out, 'w', encoding='utf-8') as f:
            json.dump({
                'phase': 'Phase 0 Step 10+11',
                'date': '2026-08-21',
                'mode': 'self_consistency',
                'all_pass': all_pass,
                'results': results,
            }, f, ensure_ascii=False, indent=2)
        print(f"[OK] {args.out}")
        if not all_pass:
            raise SystemExit(1)
    else:
        print("=" * 60)
        print("Phase 0 Step 10: real evaluation")
        print("=" * 60)
        macro, per_class = macro_mAP50(Path(args.gt), Path(args.dt))
        print(f"\nmacro mAP@0.5: {macro:.4f}")
        print(f"\nper-class AP50:")
        for k in TARGET_CAT_IDS:
            v = per_class[k]
            print(f"  {k:>2}: {v:.4f}" if not np.isnan(v) else f"  {k:>2}: N/A")
        with open(args.out, 'w', encoding='utf-8') as f:
            json.dump({
                'phase': 'Phase 0 Step 10',
                'date': '2026-08-21',
                'mode': 'real_eval',
                'macro_mAP50': macro,
                'per_class_AP50': [None if np.isnan(v) else float(v) for v in per_class],
            }, f, ensure_ascii=False, indent=2)
        print(f"\n[OK] {args.out}")

if __name__ == "__main__":
    main()
