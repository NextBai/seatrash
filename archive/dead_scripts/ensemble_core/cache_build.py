"""U2: 預測快取建構器
- D-FINE: 從現有 dfine_baseline_predictions.json 轉換為統一 cache 格式
- ECDet: 全 1512 圖推論存為統一 cache 格式
- 格式: list of dicts，順序對應 image_ids
  {image_id, file_name, ow, oh, boxes:[[x1,y1,x2,y2]], scores:[s], labels:[c]}
- NMS 前 raw 輸出 (D-FINE 300 框, ECDet 100/300 框)
"""
import sys
import io as _pwu
if sys.stdout.encoding and sys.stdout.encoding.lower() not in ('utf-8', 'utf8'):
    try:
        sys.stdout = _pwu.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    except Exception:
        pass
del _pwu
import time
import json
import argparse
import numpy as np
import torch
from pathlib import Path
from collections import defaultdict
from pycocotools.coco import COCO

PROJECT_DIR = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_DIR / 'ensemble' / 'scripts'))
from core.ensemble_dfine_ecdet import load_dfine_model, infer_dfine_single, load_ecdet_model, infer_ecdet_single

VAL_JSON = PROJECT_DIR / 'data' / 'splits' / 'val.json'
VAL_IMG_DIR = PROJECT_DIR / 'data' / 'MDImageNet' / 'images'
CACHE_DIR = PROJECT_DIR / 'ensemble' / 'outputs' / 'cache'
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def build_cache_from_baseline(model_name: str, src_json: Path, out_json: Path):
    """從 COCO 格式 baseline predictions 構建 cache（含 NMS 前 raw 300 框）"""
    print(f'[U2] {model_name}: 從 {src_json.name} 構建 cache ...')
    with open(src_json) as f:
        preds = json.load(f)

    # 按 image_id 聚合
    per_img = defaultdict(lambda: {'boxes': [], 'scores': [], 'labels': []})
    for p in preds:
        x, y, w, h = p['bbox']
        per_img[p['image_id']]['boxes'].append([x, y, x + w, y + h])
        per_img[p['image_id']]['scores'].append(p['score'])
        per_img[p['image_id']]['labels'].append(p['category_id'])

    # 與 GT 對齊
    gt = COCO(str(VAL_JSON))
    image_ids = sorted(gt.getImgIds())
    cache = []
    missing = 0
    for img_id in image_ids:
        info = gt.loadImgs(img_id)[0]
        if img_id not in per_img:
            missing += 1
            cache.append({
                'image_id': img_id,
                'file_name': info['file_name'],
                'ow': info['width'],
                'oh': info['height'],
                'boxes': [],
                'scores': [],
                'labels': [],
            })
            continue
        e = per_img[img_id]
        cache.append({
            'image_id': img_id,
            'file_name': info['file_name'],
            'ow': info['width'],
            'oh': info['height'],
            'boxes': e['boxes'],
            'scores': e['scores'],
            'labels': e['labels'],
        })

    with open(out_json, 'w') as f:
        json.dump(cache, f)
    print(f'  Saved: {out_json}  (1512 imgs, {sum(len(c["boxes"]) for c in cache)} total boxes, {missing} missing)')


def build_cache_from_inference(model_name: str, model_loader, infer_fn, out_json: Path,
                                use_ema: bool = True, max_dets: int = 300):
    """從模型推論構建 cache（NMS 前 raw 輸出）"""
    print(f'[U2] {model_name}: 推論 1512 圖 ...')
    model, postprocessor = model_loader(use_ema=use_ema)
    gt = COCO(str(VAL_JSON))
    image_ids = sorted(gt.getImgIds())
    print(f'  Total images: {len(image_ids)}')

    cache = []
    t0 = time.time()
    total_boxes = 0
    for idx, img_id in enumerate(image_ids, 1):
        info = gt.loadImgs(img_id)[0]
        img_path = VAL_IMG_DIR / info['file_name']
        if not img_path.exists():
            cache.append({
                'image_id': img_id, 'file_name': info['file_name'],
                'ow': info['width'], 'oh': info['height'],
                'boxes': [], 'scores': [], 'labels': [],
            })
            continue
        boxes, scores, labels = infer_fn(model, postprocessor, img_path)
        # 限制 NMS 前最多 max_dets
        if len(boxes) > max_dets:
            top_k = np.argsort(scores)[::-1][:max_dets]
            boxes, scores, labels = boxes[top_k], scores[top_k], labels[top_k]
        cache.append({
            'image_id': img_id, 'file_name': info['file_name'],
            'ow': info['width'], 'oh': info['height'],
            'boxes': boxes.tolist(), 'scores': scores.tolist(), 'labels': labels.tolist(),
        })
        total_boxes += len(boxes)
        if idx % 200 == 0 or idx == len(image_ids):
            print(f'  [{idx}/{len(image_ids)}] {time.time()-t0:.1f}s, {total_boxes} boxes so far', flush=True)

    with open(out_json, 'w') as f:
        json.dump(cache, f)
    print(f'  Saved: {out_json}  (1512 imgs, {total_boxes} total boxes, {time.time()-t0:.1f}s)')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', choices=['dfine', 'ecdet', 'both'], default='both')
    args = parser.parse_args()

    if args.model in ('dfine', 'both'):
        build_cache_from_baseline(
            'D-FINE',
            PROJECT_DIR / 'ensemble' / 'outputs' / 'dfine_baseline_predictions.json',
            CACHE_DIR / 'dfine_cache.json',
        )

    if args.model in ('ecdet', 'both'):
        # Check if ECDet cache already exists
        ecdet_cache = CACHE_DIR / 'ecdet_cache.json'
        if ecdet_cache.exists():
            print(f'[U2] ECDet cache already exists: {ecdet_cache}, skipping')
        else:
            build_cache_from_inference(
                'ECDet',
                load_ecdet_model, infer_ecdet_single,
                ecdet_cache, use_ema=True, max_dets=300,
            )

    print('\n[U2] Cache build complete')
    print(f'  D-FINE: {CACHE_DIR / "dfine_cache.json"}')
    print(f'  ECDet:  {CACHE_DIR / "ecdet_cache.json"}')


if __name__ == '__main__':
    main()
