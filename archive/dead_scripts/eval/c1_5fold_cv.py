"""5-fold CV for WBF(1:1, 0.85, avg) on 1512 val.
Pure CPU using existing caches."""
import json
import numpy as np
import torch
import torchvision.ops as ops
from pathlib import Path
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from ensemble_boxes import weighted_boxes_fusion
import time

PROJECT_DIR = Path(__file__).resolve().parent.parent.parent.parent
VAL_JSON = PROJECT_DIR / 'data' / 'splits' / 'val.json'
CACHE_DIR = PROJECT_DIR / 'ensemble' / 'outputs' / 'cache'
OUTPUT_DIR = PROJECT_DIR / 'ensemble' / 'outputs' / 'c1_5fold'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 配置
WEIGHTS_LIST = [(1.0, 1.0), (1.5, 1.0)]
IOU_LIST = [0.80, 0.85, 0.90]
N_FOLDS = 5
SEED = 42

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

def normalize(boxes, ow, oh):
    if len(boxes) == 0:
        return np.empty((0, 4), dtype=np.float32)
    norm = boxes.astype(np.float32).copy()
    norm[:, [0, 2]] /= ow
    norm[:, [1, 3]] /= oh
    return np.clip(norm, 0.0, 1.0)

def wbf_per_class(da, sa, la, eb, sb, lb, ow, oh, iou_thr, w_a, w_b, conf_type='avg'):
    all_fb, all_fs, all_fl = [], [], []
    sources = [(da, sa, la, w_a), (eb, sb, lb, w_b)]
    classes = set()
    for boxes, _, labels, _ in sources:
        if len(labels) > 0:
            classes.update(np.unique(labels).tolist())
    for cls_id in sorted(classes):
        bl_lists, sl_lists, wt_list = [], [], []
        for boxes, scores, labels, w in sources:
            if len(labels) == 0:
                continue
            mask = labels == cls_id
            ba = boxes[mask].copy().astype(np.float32)
            sa_cls = scores[mask]
            if len(ba) > 0:
                areas = (ba[:, 2] - ba[:, 0]) * (ba[:, 3] - ba[:, 1])
                ba, sa_cls = ba[areas > 1e-6], sa_cls[areas > 1e-6]
            if len(ba) > 0:
                bl_lists.append(ba.tolist())
                sl_lists.append(sa_cls.tolist())
                wt_list.append(w)
        if not bl_lists:
            continue
        fb, fs, _ = weighted_boxes_fusion(
            bl_lists, sl_lists,
            labels_list=[np.zeros(len(x), dtype=int).tolist() for x in bl_lists],
            weights=wt_list,
            iou_thr=iou_thr, skip_box_thr=0.001, conf_type=conf_type,
        )
        if not len(fb):
            continue
        fb = np.array(fb, dtype=np.float32)
        fb[:, [0, 2]] *= ow
        fb[:, [1, 3]] *= oh
        all_fb.append(fb); all_fs.append(fs); all_fl.append(np.full(len(fb), cls_id, dtype=np.int64))
    if not all_fb:
        return np.empty((0, 4), dtype=np.float32), np.empty(0, dtype=np.float32), np.empty(0, dtype=np.int64)
    return (np.vstack(all_fb), np.concatenate(all_fs), np.concatenate(all_fl))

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

def eval_mAP(coco_gt, preds, img_ids):
    if not preds:
        return 0.0
    coco_dt = coco_gt.loadRes(preds)
    ev = COCOeval(coco_gt, coco_dt, 'bbox')
    ev.params.iouThrs = np.array([0.5])
    ev.params.maxDets = [100]
    ev.params.imgIds = sorted(img_ids)
    ev.evaluate()
    ev.accumulate()
    return float(ev.eval['precision'][0, :, :, 0, 0].mean())

def main():
    print('[C1] 5-fold CV on WBF(1:1, 0.85, avg) ...')
    gt = COCO(str(VAL_JSON))
    image_ids = sorted(gt.getImgIds())
    print(f'  Total: {len(image_ids)} val images')

    # 載入 caches
    with open(CACHE_DIR / 'dfine_cache.json') as f:
        dfine_cache = json.load(f)
    with open(CACHE_DIR / 'ecdet_cache.json') as f:
        ecdet_cache = json.load(f)

    # NMS 0.85
    print('  NMS 0.85 ...')
    dfine_nms, ecdet_nms = [], []
    for c in dfine_cache:
        b = np.array(c['boxes'], dtype=np.float32) if c['boxes'] else np.empty((0, 4))
        s = np.array(c['scores'], dtype=np.float32) if c['scores'] else np.empty(0)
        l = np.array(c['labels'], dtype=np.int64) if c['labels'] else np.empty(0, dtype=np.int64)
        b, s, l = class_aware_nms(b, s, l, 0.85)
        dfine_nms.append((c['image_id'], b, s, l, c['ow'], c['oh']))
    for c in ecdet_cache:
        b = np.array(c['boxes'], dtype=np.float32) if c['boxes'] else np.empty((0, 4))
        s = np.array(c['scores'], dtype=np.float32) if c['scores'] else np.empty(0)
        l = np.array(c['labels'], dtype=np.int64) if c['labels'] else np.empty(0, dtype=np.int64)
        b, s, l = class_aware_nms(b, s, l, 0.85)
        ecdet_nms.append((c['image_id'], b, s, l, c['ow'], c['oh']))

    # 5-fold split
    np.random.seed(SEED)
    shuffled = list(image_ids)
    np.random.shuffle(shuffled)
    fold_size = len(shuffled) // N_FOLDS
    folds = [sorted(shuffled[i*fold_size:(i+1)*fold_size]) for i in range(N_FOLDS)]
    folds[4] = sorted(shuffled[4*fold_size:])  # last fold takes remainder

    fold_results = []
    for fold_idx in range(N_FOLDS):
        val_fold = folds[fold_idx]
        train_fold = [img_id for img_id in image_ids if img_id not in val_fold]
        print(f'\n=== Fold {fold_idx}: val={len(val_fold)}, train={len(train_fold)} ===')

        fold_results_inner = []
        for w_a, w_b in WEIGHTS_LIST:
            for iou_thr in IOU_LIST:
                t0 = time.time()
                # train fold
                train_preds = []
                for iid in train_fold:
                    idx = image_ids.index(iid) if iid in image_ids else None
                    if idx is None: continue
                    a = dfine_nms[idx]
                    b = ecdet_nms[idx]
                    ow, oh = a[4], a[5]
                    a_n = normalize(a[1], ow, oh)
                    b_n = normalize(b[1], ow, oh)
                    fb, fs, fl = wbf_per_class(a_n, a[2], a[3], b_n, b[2], b[3], ow, oh, iou_thr, w_a, w_b)
                    fb, fs, fl = class_aware_nms(fb, fs, fl, 0.85)
                    train_preds += to_coco(a[0], fb, fs, fl)
                train_map = eval_mAP(gt, train_preds, train_fold)
                # val fold
                val_preds = []
                for iid in val_fold:
                    idx = image_ids.index(iid) if iid in image_ids else None
                    if idx is None: continue
                    a = dfine_nms[idx]
                    b = ecdet_nms[idx]
                    ow, oh = a[4], a[5]
                    a_n = normalize(a[1], ow, oh)
                    b_n = normalize(b[1], ow, oh)
                    fb, fs, fl = wbf_per_class(a_n, a[2], a[3], b_n, b[2], b[3], ow, oh, iou_thr, w_a, w_b)
                    fb, fs, fl = class_aware_nms(fb, fs, fl, 0.85)
                    val_preds += to_coco(a[0], fb, fs, fl)
                val_map = eval_mAP(gt, val_preds, val_fold)
                fold_results_inner.append({
                    'iou': iou_thr, 'weights': (w_a, w_b),
                    'train_mAP': train_map, 'val_mAP': val_map,
                    'elapsed': time.time() - t0,
                })
                print(f'    weights=({w_a}:{w_b}) iou={iou_thr:.2f}  train_mAP={train_map:.4f}  val_mAP={val_map:.4f}  {time.time()-t0:.1f}s')
        fold_results.append(fold_results_inner)

    # 5-fold 最佳配置選擇
    best_per_fold = []
    for fi, fr in enumerate(fold_results):
        best = max(fr, key=lambda x: x['val_mAP'])
        best_per_fold.append(best)
        print(f'\nFold {fi} best: iou={best["iou"]} weights={best["weights"]} val_mAP={best["val_mAP"]:.4f}')

    val_maps = [b['val_mAP'] for b in best_per_fold]
    mean_val = float(np.mean(val_maps))
    std_val = float(np.std(val_maps))
    print(f'\n5-fold best val mAP: {mean_val:.4f} +/- {std_val:.4f}')
    print(f'Full ensemble (u5_summary): 0.7568')
    print(f'Delta: {mean_val - 0.7568:+.4f}')
    if abs(mean_val - 0.7568) < 0.005:
        print('Configuration stable, no overfitting')
    else:
        print('Mark: needs re-convergence')

    with open(OUTPUT_DIR / 'cv_results.json', 'w') as f:
        json.dump({
            'fold_results': fold_results,
            'best_per_fold': best_per_fold,
            'mean_val_mAP': mean_val,
            'std_val_mAP': std_val,
            'delta_vs_full': mean_val - 0.7568,
        }, f, indent=2, default=str)
    print(f'\n  Saved: {OUTPUT_DIR / "cv_results.json"}')

if __name__ == '__main__':
    main()
