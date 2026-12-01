#!/usr/bin/env python3
"""D-FINE baseline single-model validation with per-class AP"""
import sys
import time
import json
import numpy as np
from pathlib import Path
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

PROJECT_DIR = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_DIR / 'ensemble' / 'scripts'))
from core.ensemble_dfine_ecdet import load_dfine_model, infer_dfine_single

VAL_JSON = PROJECT_DIR / "data" / "splits" / "val.json"
VAL_IMG_DIR = PROJECT_DIR / "data" / "MDImageNet" / "images"

def evaluate():
    print('[INFO] Loading D-FINE model...')
    model, postprocessor = load_dfine_model()

    coco_gt = COCO(str(VAL_JSON))
    image_ids = sorted(coco_gt.getImgIds())
    print(f'[INFO] Full validation: {len(image_ids)} images')

    results = []
    start = time.time()

    for i, img_id in enumerate(image_ids, 1):
        img_info = coco_gt.loadImgs(img_id)[0]
        img_path = VAL_IMG_DIR / img_info['file_name']

        boxes, scores, labels = infer_dfine_single(model, postprocessor, img_path)

        for box, score, label in zip(boxes, scores, labels):
            x1, y1, x2, y2 = box
            results.append({
                'image_id': img_id,
                'category_id': int(label),
                'bbox': [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                'score': float(score)
            })

        if i % 100 == 0 or i == len(image_ids):
            elapsed = time.time() - start
            print(f'[{i}/{len(image_ids)}] {elapsed:.1f}s ({elapsed/i:.2f}s/img)')

    if len(results) == 0:
        print('[ERROR] No predictions')
        return

    # Save predictions
    out_json = PROJECT_DIR / 'ensemble' / 'outputs' / 'dfine_baseline_predictions.json'
    with open(out_json, 'w') as f:
        json.dump(results, f)
    print(f'[INFO] Saved: {out_json}')

    coco_dt = coco_gt.loadRes(results)
    coco_eval = COCOeval(coco_gt, coco_dt, 'bbox')
    coco_eval.params.iouThrs = np.array([0.5])
    coco_eval.params.maxDets = [100]
    coco_eval.evaluate()
    coco_eval.accumulate()

    # Per-class AP
    precision = coco_eval.eval['precision'][0, :, :, 0, 0]
    per_class_ap = np.mean(precision, axis=0)

    print(f'\n[PER-CLASS AP@0.5]')
    cats = sorted(coco_gt.cats.items(), key=lambda x: x[0])
    for (cat_id, cat_info), ap in zip(cats, per_class_ap):
        print(f'  {cat_id:2d} {cat_info["name"]:20s} {ap:.4f}')

    coco_eval.summarize()

    print(f'\n[RESULT]')
    print(f'  mAP@0.5: {coco_eval.stats[0]:.4f}')
    print(f'  Predictions: {len(results)}')

if __name__ == '__main__':
    evaluate()
