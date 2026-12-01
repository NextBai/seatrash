"""Per-class F1-optimal confidence thresholds for WBF best config."""
import sys, json, time
import numpy as np
import torch
import torchvision.ops as ops
from pathlib import Path
from pycocotools.coco import COCO

PROJECT_DIR = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(PROJECT_DIR))
from ensemble.scripts.wbf_sweeps.u5_t1_t3_sweep import (
    class_aware_nms, normalize, run_wbf_per_class, to_coco, coco_eval
)

VAL_JSON = PROJECT_DIR / 'data' / 'splits' / 'val.json'
CACHE_DIR = PROJECT_DIR / 'ensemble' / 'outputs' / 'cache'
OUTPUT_DIR = PROJECT_DIR / 'ensemble' / 'outputs' / 'c2_thresholds'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load GT
gt = COCO(str(VAL_JSON))
all_img_ids = sorted(gt.getImgIds())
cat_ids = sorted(gt.getCatIds())
cat_id_to_name = {c: gt.cats[c]['name'] for c in cat_ids}
gt_count = {c: 0 for c in cat_ids}
for ann_id in gt.getAnnIds():
    a = gt.loadAnns(ann_id)[0]
    gt_count[a['category_id']] += 1
print(f'GT counts per cat: {gt_count}')

# Load caches
with open(CACHE_DIR / 'dfine_cache.json') as f:
    dfine_cache = json.load(f)
with open(CACHE_DIR / 'ecdet_cache.json') as f:
    ecdet_cache = json.load(f)

# NMS 0.85
print('[C2] NMS 0.85 ...')
t0 = time.time()
dfine_nms, ecdet_nms = [], []
for dc, ec in zip(dfine_cache, ecdet_cache):
    assert dc['image_id'] == ec['image_id'], f'image_id mismatch: {dc["image_id"]} vs {ec["image_id"]}'
    db = np.array(dc['boxes'], dtype=np.float32) if dc['boxes'] else np.empty((0, 4))
    ds = np.array(dc['scores'], dtype=np.float32) if dc['scores'] else np.empty(0)
    dl = np.array(dc['labels'], dtype=np.int64) if dc['labels'] else np.empty(0, dtype=np.int64)
    eb = np.array(ec['boxes'], dtype=np.float32) if ec['boxes'] else np.empty((0, 4))
    es = np.array(ec['scores'], dtype=np.float32) if ec['scores'] else np.empty(0)
    el = np.array(ec['labels'], dtype=np.int64) if ec['labels'] else np.empty(0, dtype=np.int64)
    db, ds, dl = class_aware_nms(db, ds, dl, 0.85)
    eb, es, el = class_aware_nms(eb, es, el, 0.85)
    dfine_nms.append((dc['image_id'], db, ds, dl, dc['ow'], dc['oh']))
    ecdet_nms.append((ec['image_id'], eb, es, el, ec['ow'], ec['oh']))
print(f'  Done: {time.time()-t0:.1f}s')

# Run WBF all 1512 images, collect all detections with match labels
print('[C2] WBF all 1512 + match ...')
t0 = time.time()
all_dets = []  # list of dicts: score, pred_class, img_id, matched
img_gt_cache = {}
for a, b in zip(dfine_nms, ecdet_nms):
    iid = a[0]
    ow, oh = a[4], a[5]
    a_n = normalize(a[1], ow, oh)
    b_n = normalize(b[1], ow, oh)
    fb, fs, fl = run_wbf_per_class(a_n, a[2], a[3], b_n, b[2], b[3], ow, oh, 0.85, 1.0, 1.0, conf_type='avg')
    fb, fs, fl = class_aware_nms(fb, fs, fl, 0.85)
    # Cache GT for this image
    if iid not in img_gt_cache:
        img_gt_cache[iid] = gt.loadAnns(gt.getAnnIds(imgIds=[iid]))
    img_gt = img_gt_cache[iid]
    for k in range(len(fb)):
        x1, y1, x2, y2 = fb[k]
        cat = int(fl[k])
        # Match detection to any same-category GT box at IoU >= 0.5
        matched = False
        for g in img_gt:
            if g['category_id'] != cat:
                continue
            gx1, gy1, gw, gh = g['bbox']
            gx2, gy2 = gx1 + gw, gy1 + gh
            ix1, iy1 = max(x1, gx1), max(y1, gy1)
            ix2, iy2 = min(x2, gx2), min(y2, gy2)
            iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
            inter = iw * ih
            union = (x2 - x1) * (y2 - y1) + gw * gh - inter
            if union > 0 and inter / union >= 0.5:
                matched = True
                break
        all_dets.append({
            'score': float(fs[k]),
            'pred_class': cat,
            'img_id': iid,
            'matched': matched,
        })
print(f'  Total detections: {len(all_dets)} ({time.time()-t0:.1f}s)')

# Per-class F1-optimal threshold
print('\n[C2] Per-class F1-optimal threshold ...')
CANDIDATES = [0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
results = {}
for cat in cat_ids:
    cat_dets = [d for d in all_dets if d['pred_class'] == cat]
    n_gt = gt_count[cat]
    if len(cat_dets) < 3 or n_gt < 5:
        results[cat] = {'thresh': None, 'f1': None, 'note': f'TAIL_CLASS (n_gt={n_gt}, n_dets={len(cat_dets)})'}
        continue
    best_f1, best_thr = 0.0, 0.5
    for thr in CANDIDATES:
        kept = [d for d in cat_dets if d['score'] >= thr]
        tp = sum(1 for d in kept if d['matched'])
        fp = sum(1 for d in kept if not d['matched'])
        fn = n_gt - tp
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0
        rec = tp / n_gt if n_gt > 0 else 0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0
        if f1 > best_f1:
            best_f1, best_thr = f1, thr
    results[cat] = {'thresh': best_thr, 'f1': best_f1, 'note': 'normal'}

# Print table
print(f'\n{"CatID":>6}  {"Name":25s}  {"GT":>5}  {"Dets":>6}  {"BestThresh":>11}  {"F1":>6}')
print('-' * 70)
for cat in cat_ids:
    r = results[cat]
    name = cat_id_to_name.get(cat, '?')
    n_dets = sum(1 for d in all_dets if d['pred_class'] == cat)
    thresh_str = f'{r["thresh"]:.3f}' if r['thresh'] is not None else f'smoothed:{r.get("thresh_smoothed", 0.05):.3f}'
    f1_val = r.get('f1') or 0
    print(f'{cat:>6}  {name[:25]:25s}  {gt_count[cat]:>5}  {n_dets:>6}  {thresh_str:>11}  {f1_val:.4f}')

# Smooth tail classes using neighbors
for cat in cat_ids:
    if results[cat].get('note', '').startswith('TAIL'):
        nbrs = []
        for delta in [-1, 1]:
            if results.get(cat + delta, {}).get('thresh') is not None:
                nbrs.append(results[cat + delta]['thresh'])
            elif results.get(cat + delta, {}).get('thresh_smoothed') is not None:
                nbrs.append(results[cat + delta]['thresh_smoothed'])
        if nbrs:
            results[cat]['thresh_smoothed'] = float(np.mean(nbrs))
        else:
            results[cat]['thresh_smoothed'] = 0.05
        results[cat]['note'] = f'TAIL_CLASS (smoothed from {nbrs} -> {results[cat]["thresh_smoothed"]})'

# Apply per-class thresholds and re-run COCOeval
print('\n[C2] Filtered WBF COCOeval ...')
t0 = time.time()
filtered_preds = []
for a, b in zip(dfine_nms, ecdet_nms):
    iid = a[0]
    ow, oh = a[4], a[5]
    a_n = normalize(a[1], ow, oh)
    b_n = normalize(b[1], ow, oh)
    fb, fs, fl = run_wbf_per_class(a_n, a[2], a[3], b_n, b[2], b[3], ow, oh, 0.85, 1.0, 1.0, conf_type='avg')
    fb, fs, fl = class_aware_nms(fb, fs, fl, 0.85)
    for k in range(len(fb)):
        cat = int(fl[k])
        thr = results[cat].get('thresh') or results[cat].get('thresh_smoothed', 0.05)
        if fs[k] >= thr:
            filtered_preds += to_coco(iid, fb[k:k+1], fs[k:k+1], fl[k:k+1])
filtered_map = coco_eval(gt, filtered_preds)
print(f'  Filtered mAP@0.5 = {filtered_map:.4f} ({time.time()-t0:.1f}s)')

# Original mAP
print('[C2] Original WBF COCOeval ...')
t0 = time.time()
orig_preds = []
for a, b in zip(dfine_nms, ecdet_nms):
    iid = a[0]; ow, oh = a[4], a[5]
    a_n = normalize(a[1], ow, oh)
    b_n = normalize(b[1], ow, oh)
    fb, fs, fl = run_wbf_per_class(a_n, a[2], a[3], b_n, b[2], b[3], ow, oh, 0.85, 1.0, 1.0, conf_type='avg')
    fb, fs, fl = class_aware_nms(fb, fs, fl, 0.85)
    orig_preds += to_coco(iid, fb, fs, fl)
orig_map = coco_eval(gt, orig_preds)
print(f'  Original mAP@0.5 = {orig_map:.4f} ({time.time()-t0:.1f}s)')

delta = filtered_map - orig_map
print(f'\nDelta: {delta:+.4f}  ({filtered_map:.4f} vs {orig_map:.4f})')

# Save
out = {
    'per_class': {int(c): results[c] for c in cat_ids},
    'gt_count': gt_count,
    'original_mAP': orig_map,
    'filtered_mAP': filtered_map,
    'delta': delta,
}
with open(OUTPUT_DIR / 'per_class_thresholds.json', 'w') as f:
    json.dump(out, f, indent=2, default=str)
print(f'\nSaved: {OUTPUT_DIR / "per_class_thresholds.json"}')
