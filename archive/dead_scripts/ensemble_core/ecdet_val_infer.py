#!/usr/bin/env python3
"""ECDet-X single-model validation using ensemble harness"""
import sys
import time
import json
import numpy as np
from pathlib import Path
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

PROJECT_DIR = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_DIR / 'ensemble' / 'scripts'))
from core.ensemble_dfine_ecdet import load_ecdet_model, infer_ecdet_single

VAL_JSON = PROJECT_DIR / "data" / "splits" / "val.json"
VAL_IMG_DIR = PROJECT_DIR / "data" / "MDImageNet" / "images"

def evaluate():
    print('[INFO] Loading ECDet-X model...')
    model, postprocessor = load_ecdet_model()

    coco_gt = COCO(str(VAL_JSON))
    image_ids = sorted(coco_gt.getImgIds())
    print(f'[INFO] Full validation: {len(image_ids)} images')

    results = []
    start = time.time()

    for i, img_id in enumerate(image_ids, 1):
        img_info = coco_gt.loadImgs(img_id)[0]
        img_path = VAL_IMG_DIR / img_info['file_name']

        boxes, scores, labels = infer_ecdet_single(model, postprocessor, img_path)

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

    coco_dt = coco_gt.loadRes(results)
    coco_eval = COCOeval(coco_gt, coco_dt, 'bbox')
    coco_eval.params.iouThrs = [0.5]
    coco_eval.params.maxDets = [100]
    coco_eval.evaluate()
    coco_eval.accumulate()

    # Direct access stats[0] = mAP@0.5
    stats = coco_eval.stats if hasattr(coco_eval, 'stats') else [0.0]
    map50 = coco_eval.eval['precision'][0, :, :, 0, 2].mean()

    print(f'\n[RESULT]')
    print(f'  mAP@0.5: {map50:.4f}')
    print(f'  Expected: 0.7094±0.005')
    print(f'  Predictions: {len(results)}')

if __name__ == '__main__':
    evaluate()
