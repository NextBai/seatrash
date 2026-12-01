"""Z0: RF-DETR-L 精確評估 (best_ema.pth via 驗證過 harness)
- Load RFDETRLarge(34 classes, 960)
- Load checkpoint_best_ema.pth
- Inference 1512 val images → cache
- NMS 0.85 → COCOeval with imgIds
- 精確 mAP@0.5 + per-class AP@0.5 for cat 32/31/30/26/19/18/25
"""
import sys
import io as _pwu
# Fix Windows cp950
if sys.stdout.encoding and sys.stdout.encoding.lower() not in ('utf-8', 'utf8'):
    try:
        sys.stdout = _pwu.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    except Exception:
        pass
if sys.stderr.encoding and sys.stderr.encoding.lower() not in ('utf-8', 'utf8'):
    try:
        sys.stderr = _pwu.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')
    except Exception:
        pass
del _pwu

import time
import json
import torch
import numpy as np
import torch.nn as nn
import torchvision.ops as ops
from pathlib import Path
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

PROJECT_DIR = Path(__file__).resolve().parent.parent.parent
VAL_JSON = PROJECT_DIR / 'data' / 'splits' / 'val.json'
VAL_IMG_DIR = PROJECT_DIR / 'data' / 'MDImageNet' / 'images'
CKPT_PATH = PROJECT_DIR / 'assets' / 'weights' / 'rfdetr_l' / 'checkpoints' / 'checkpoint_best_ema.pth'
CACHE_OUT = PROJECT_DIR / 'ensemble' / 'outputs' / 'cache' / 'rfdetr_l_cache.json'
OUTPUT_DIR = PROJECT_DIR / 'ensemble' / 'outputs' / 'z0_eval'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device('cuda')
INFER_SIZE = 960
NMS_IOU = 0.85
TOP_K = 300
TARGET_CATS = [32, 31, 30, 26, 19, 18, 25]  # aluminum, non_food_plastic, non_pet_food, anthropogenic, other, toothbrush, net_like


def class_aware_nms(boxes, scores, labels, iou_thr):
    if len(boxes) == 0:
        return boxes, scores, labels
    keep = ops.batched_nms(
        torch.from_numpy(boxes).float(),
        torch.from_numpy(scores).float(),
        torch.from_numpy(labels).long(),
        iou_thr,
    )
    return boxes[keep], scores[keep], labels[keep]


def to_coco(img_id, boxes, scores, labels):
    out = []
    for i in range(len(boxes)):
        x1, y1, x2, y2 = boxes[i]
        out.append({
            'image_id': int(img_id),
            'category_id': int(labels[i]),
            'bbox': [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
            'score': float(scores[i]),
        })
    return out


def coco_mAP(preds):
    if not preds:
        return 0.0, np.zeros(34)
    coco_dt = gt.loadRes(preds)
    ev = COCOeval(gt, coco_dt, 'bbox')
    ev.params.iouThrs = np.array([0.5])
    ev.params.maxDets = [100]
    ev.params.imgIds = sorted({p['image_id'] for p in preds})
    ev.evaluate()
    ev.accumulate()
    ap50 = float(ev.eval['precision'][0, :, :, 0, 0].mean())
    per_class = np.mean(ev.eval['precision'][0, :, :, 0, 0], axis=0)
    return ap50, per_class


def main():
    global gt
    gt = COCO(str(VAL_JSON))
    image_ids = sorted(gt.getImgIds())
    print(f'[Z0] GT: {len(image_ids)} imgs, {len(gt.cats)} cats')

    # Load RF-DETR-L
    # NOTE: use from_checkpoint() — standard per Context7/RF-DETR docs.
    # It auto-reads num_classes & resolution from the .pth.  Avoids the
    # "ModelContext has no load_state_dict" trap AND the "checkpoint has
    # 90 classes but model configured for 34" silent head re-init warning.
    print('\n[Z0] 載入 RFDETRLarge.from_checkpoint(best_ema.pth) ...')
    t0 = time.time()
    from rfdetr import RFDETRLarge
    model = RFDETRLarge.from_checkpoint(str(CKPT_PATH))
    print(f'  type model: {type(model).__name__}, num_classes={getattr(model.model, "num_classes", "?")}, resolution={getattr(model.model, "resolution", "?")}')
    print(f'  Load: {time.time()-t0:.1f}s')

    # Inference
    print('\n[Z0] 推論 1512 val 圖 → cache ...')
    cache = []
    n_done = 0
    t1 = time.time()
    total_boxes = 0
    for idx, img_id in enumerate(image_ids, 1):
        info = gt.loadImgs(img_id)[0]
        img_path = VAL_IMG_DIR / info['file_name']
        if not img_path.exists():
            cache.append({'image_id': img_id, 'file_name': info['file_name'],
                          'ow': info['width'], 'oh': info['height'],
                          'boxes': [], 'scores': [], 'labels': []})
            continue
        try:
            # RF-DETR-L predict 標準 API; 須傳 str (Path 物件在內部 * 計算時崩)
            with torch.inference_mode(), torch.amp.autocast('cuda', dtype=torch.bfloat16):
                det = model.predict(str(img_path), threshold=0.0)
            if len(det) > 0:
                boxes = det.xyxy.cpu().numpy() if hasattr(det.xyxy, 'cpu') else np.array(det.xyxy)
                scores = det.confidence.cpu().numpy() if hasattr(det.confidence, 'cpu') else np.array(det.confidence)
                labels = det.class_id.cpu().numpy() if hasattr(det.class_id, 'cpu') else np.array(det.class_id)
                if len(scores) > TOP_K:
                    top = np.argsort(scores)[::-1][:TOP_K]
                    boxes, scores, labels = boxes[top], scores[top], labels[top]
            else:
                boxes = np.empty((0, 4))
                scores = np.empty(0)
                labels = np.empty(0, dtype=int)
        except Exception as e:
            print(f'  [WARN] img {img_id} inference failed: {e}')
            boxes = np.empty((0, 4))
            scores = np.empty(0)
            labels = np.empty(0, dtype=int)

        cache.append({
            'image_id': img_id, 'file_name': info['file_name'],
            'ow': info['width'], 'oh': info['height'],
            'boxes': boxes.tolist(), 'scores': scores.tolist(), 'labels': labels.tolist(),
        })
        total_boxes += len(boxes)
        n_done += 1
        if idx % 200 == 0 or idx == len(image_ids):
            print(f'  [{idx}/{len(image_ids)}] {time.time()-t1:.1f}s, {total_boxes} boxes', flush=True)

    with open(CACHE_OUT, 'w') as f:
        json.dump(cache, f)
    print(f'  Saved: {CACHE_OUT} ({len(cache)} imgs, {total_boxes} boxes)')

    # NMS 0.85 + eval
    print(f'\n[Z0] NMS 0.85 ...')
    preds = []
    n_total = 0
    for c in cache:
        b = np.array(c['boxes'], dtype=np.float32) if c['boxes'] else np.empty((0, 4))
        s = np.array(c['scores'], dtype=np.float32) if c['scores'] else np.empty(0)
        l = np.array(c['labels'], dtype=np.int64) if c['labels'] else np.empty(0, dtype=int)
        b, s, l = class_aware_nms(b, s, l, NMS_IOU)
        preds += to_coco(c['image_id'], b, s, l)
        n_total += len(b)
    print(f'  post-NMS: {n_total} boxes')

    ap50, per_class = coco_mAP(preds)
    print(f'\n[Z0 RESULT]')
    print(f'  mAP@0.5 = {ap50:.6f}')
    print(f'  Target cats AP@0.5:')
    for c in TARGET_CATS:
        name = gt.cats[c]['name']
        print(f'    cat {c:>2} {name:<30}: AP@0.5 = {per_class[c]:.6f}')

    # Save result
    with open(OUTPUT_DIR / 'z0_rfdetr_l_eval.json', 'w') as f:
        json.dump({
            'mAP@0.5': ap50,
            'target_cats_AP@0.5': {c: float(per_class[c]) for c in TARGET_CATS},
            'all_AP@0.5': {gt.cats[c]['name']: float(per_class[c]) for c in range(34)},
            'checkpoint': str(CKPT_PATH),
            'n_images': len(image_ids),
            'n_boxes_post_nms': n_total,
        }, f, indent=2)
    print(f'\n  Saved: {OUTPUT_DIR / "z0_rfdetr_l_eval.json"}')


if __name__ == '__main__':
    main()
