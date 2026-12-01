#!/usr/bin/env python3
"""3-source WBF 5-fold cross-validation sweep."""

import json
import numpy as np
import warnings
from pathlib import Path
from itertools import product
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

warnings.filterwarnings("ignore", module="ensemble_boxes")

try:
    from ensemble_boxes import weighted_boxes_fusion
except ImportError:
    raise SystemExit("pip install ensemble-boxes")

# Paths
CACHE_DIR = Path(__file__).parent.parent.parent / "outputs" / "cache"
SPLITS_VAL = Path(__file__).parent.parent.parent.parent / "data" / "splits" / "val.json"
OUT_DIR = Path(__file__).parent.parent.parent / "outputs" / "c1_5fold_v2"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Load caches
def load_cache(path):
    with open(path) as f:
        raw = json.load(f)
    out = {}
    for entry in raw:
        img_id = entry["image_id"]
        ow, oh = entry["ow"], entry["oh"]
        boxes = np.array(entry["boxes"], dtype=np.float32)
        if boxes.ndim == 1:
            boxes = boxes.reshape(1, 4)
        scores = np.array(entry["scores"], dtype=np.float32)
        labels = np.array(entry["labels"], dtype=np.int64)
        out[img_id] = {"b": boxes, "s": scores, "l": labels, "ow": ow, "oh": oh}
    return out


print("Loading caches...")
dfine_all = load_cache(CACHE_DIR / "dfine_cache.json")
ecdet_all = load_cache(CACHE_DIR / "ecdet_cache.json")
rfdetr_all = load_cache(CACHE_DIR / "rfdetr_l_cache.json")

MODEL_MAP = {"dfine": dfine_all, "ecdet": ecdet_all, "rfdetr": rfdetr_all}

with open(SPLITS_VAL) as f:
    coco_gt_raw = json.load(f)

all_val_ids = sorted([img["id"] for img in coco_gt_raw["images"]])
print(f"Total val images: {len(all_val_ids)}")

# 5-fold split (sorted by image_id, deterministic)
n_folds = 5
fold_size = len(all_val_ids) // n_folds
remainder = len(all_val_ids) % n_folds
folds = []
idx = 0
for i in range(n_folds):
    size = fold_size + (1 if i < remainder else 0)
    folds.append(all_val_ids[idx : idx + size])
    idx += size
assert sum(len(f) for f in folds) == len(all_val_ids)
for i, f in enumerate(folds):
    print(f"  Fold {i}: {len(f)} images")

# Build GLOBAL GT COCO once (all categories always defined across all folds)
cat_map = {c["id"]: c for c in coco_gt_raw["categories"]}
coco_gt_full = COCO()
coco_gt_full.dataset = {
    "images": coco_gt_raw["images"],
    "annotations": coco_gt_raw["annotations"],
    "categories": list(cat_map.values()),
}
coco_gt_full.createIndex()
print(f"Global GT COCO: {len(coco_gt_raw['images'])} imgs, {len(coco_gt_raw['annotations'])} anns, {len(cat_map)} cats")

# Index GT annotations per image_id (used for diagnostics)
gt_by_img = {}
for ann in coco_gt_raw["annotations"]:
    gt_by_img.setdefault(ann["image_id"], []).append(ann)


def wbf_per_image(img_id, wts, iou_thr, conf_type):
    """Return COCO-format pred list for one image after per-class WBF fusion of 3 models."""
    # Collect per-model predictions into {class_id: (boxes_Nx4_normed, scores_N)}
    class_data = {}  # cls -> {"dfine": [nb], "ecdet": [nb], "rfdetr": [nb]}
    img_dims = None
    for name in ["dfine", "ecdet", "rfdetr"]:
        cache = MODEL_MAP[name]
        if img_id not in cache:
            continue
        entry = cache[img_id]
        if img_dims is None:
            img_dims = (entry["ow"], entry["oh"])
        b = entry["b"].astype(np.float32)
        s = entry["s"].astype(np.float32)
        l = entry["l"].astype(np.int64)
        ow, oh = entry["ow"], entry["oh"]
        nb = b / np.asarray([ow, oh, ow, oh], dtype=np.float32)
        nb[:, [0, 2]] = nb[:, [0, 2]].clip(0.0, 1.0)
        nb[:, [1, 3]] = nb[:, [1, 3]].clip(0.0, 1.0)
        area = (nb[:, 2] - nb[:, 0]) * (nb[:, 3] - nb[:, 1])
        keep = (area > 1e-6) & (s > 0.15)
        if not keep.any():
            continue
        for cls_idx in range(len(l)):
            cls = int(l[cls_idx])
            if cls > 33:
                continue
            if cls not in class_data:
                class_data[cls] = {"dfine": [], "ecdet": [], "rfdetr": []}
            class_data[cls][name].append({
                "box": nb[cls_idx].tolist(),
                "score": float(s[cls_idx]),
            })

    if not class_data:
        return []
    ow, oh = img_dims

    # Per-class WBF (same pattern as proven ensemble_dfine_ecdet.py)
    results = []
    for cls, sources in class_data.items():
        bl = []; sl = []
        for model_name, weight in zip(["dfine", "ecdet", "rfdetr"], wts):
            if model_name in sources and len(sources[model_name]) > 0:
                bl.append([d["box"] for d in sources[model_name]])
                sl.append([d["score"] for d in sources[model_name]])
        if not bl:
            continue
        # Map sweep weights to contributing models
        model_weights = []
        mi = 0
        for mn in ["dfine", "ecdet", "rfdetr"]:
            if mn in sources and len(sources[mn]) > 0:
                model_weights.append(float(wts[mi]))
                mi += 1
        fused_b, fused_s, fused_l = weighted_boxes_fusion(
            bl, sl,
            labels_list=[[0] * len(b) for b in bl],
            weights=model_weights,
            iou_thr=iou_thr,
            conf_type=conf_type,
            skip_box_thr=0.0001,
        )
        fused_denorm = np.array(fused_b) * np.asarray([ow, oh, ow, oh], dtype=np.float32)
        for i in range(len(fused_s)):
            x1, y1, x2, y2 = fused_denorm[i][:4]
            ww, hh = x2 - x1, y2 - y1
            if ww <= 0 or hh <= 0:
                continue
            results.append({
                "image_id": int(img_id),
                "category_id": int(fused_l[i]),
                "bbox": [float(x1), float(y1), float(ww), float(hh)],
                "score": float(fused_s[i]),
            })
    return results


# Sweep params
WEIGHTS = [(2, 2, 1), (1, 1, 1), (3, 2, 1), (1, 2, 1), (2, 1, 1)]
IOU_THR = [0.80, 0.85, 0.90]
CONF_TYPES = ["avg", "max"]
configs = list(product(WEIGHTS, IOU_THR, CONF_TYPES))
print(f"\nSweep: {len(configs)} configs x {n_folds} folds = {len(configs) * n_folds} evaluations\n")

results = {}

for ci, (wts, iou, ctype) in enumerate(configs, 1):
    cfg_key = (wts, iou, ctype)
    fold_maps = []
    for fi, val_ids in enumerate(folds):
        all_preds_coco = []
        for img_id in val_ids:
            preds = wbf_per_image(img_id, wts, iou, ctype)
            all_preds_coco.extend(preds)

        if len(all_preds_coco) == 0:
            fold_maps.append(0.0)
            print(f"[{ci}/{len(configs)}] fold {fi}: NO preds", flush=True)
            continue

        # Build fold-specific GT but KEEP ALL 34 categories defined
        fold_anns = [a for iid in val_ids for a in gt_by_img.get(iid, [])]
        fold_imgs = [img for img in coco_gt_raw["images"] if img["id"] in set(val_ids)]
        # Use ALL 34 categories (from cat_map), not just those present in fold annotations
        coco_gt_fold = COCO()
        coco_gt_fold.dataset = {
            "images": fold_imgs,
            "annotations": fold_anns,
            "categories": list(cat_map.values()),
        }
        coco_gt_fold.createIndex()

        coco_dt = coco_gt_fold.loadRes(all_preds_coco)
        ev = COCOeval(coco_gt_fold, coco_dt, "bbox")
        ev.params.imgIds = val_ids
        ev.params.iouThrs = np.array([0.5])
        ev.params.maxDets = [100]
        ev.evaluate()
        ev.accumulate()

        if len(ev.stats) > 0:
            ap50 = float(ev.stats[0])
        else:
            prec = ev.eval.get("precision", np.array([]))
            nz = int(np.count_nonzero(prec)) if prec.size > 0 else 0
            rec = ev.eval.get("recall", np.array([-1]))
            print(f"[{ci}/{len(configs)}] fold {fi}: WARN stats=0 prec_nz={nz} rec_min={rec.min():.2f}", flush=True)
            ap50 = 0.0
        fold_maps.append(ap50)

    results[cfg_key] = fold_maps
    mm = np.mean(fold_maps)
    sm = np.std(fold_maps)
    print(f"[{ci}/{len(configs)}] wts={wts} iou={iou} conf={ctype}: mean={mm:.4f} std={sm:.4f}", flush=True)

# Aggregate
ranked = sorted(results.items(), key=lambda x: -np.mean(x[1]))
current_key = ((2, 2, 1), 0.85, "avg")
current_ap = results.get(current_key, [])
current_mean = float(np.mean(current_ap)) if current_ap else 0

print("\n=== RANKED CONFIGS ===")
for rank, (cfg, vals) in enumerate(ranked, 1):
    m = np.mean(vals)
    s = np.std(vals)
    mn = min(vals)
    marker = " <-- CURRENT" if cfg == current_key else ""
    print(f"  #{rank} {cfg}: mean={m:.4f} std={s:.4f} min={mn:.4f}{marker}")

# Recommendation
recommendation_cfg = ranked[0][0]
reason = ""
for cfg, vals in ranked:
    mc = np.mean(vals)
    deltas = [v - cv for v, cv in zip(vals, current_ap)]
    if mc > current_mean + 0.005 and all(d > -0.002 for d in deltas):
        reason = f"beats current by {mc - current_mean:.4f} consistently across all folds"
        recommendation_cfg = cfg
        break

if recommendation_cfg == current_key:
    rec_text = (
        f"Stick with the current config (weights=(2,2,1), iou_thr=0.85, conf_type=avg) "
        f"-- it has the highest mean mAP@0.5 ({current_mean:.4f}) or no alternative beats it "
        f">0.005 consistently across all 5 folds."
    )
else:
    w, io, ct = recommendation_cfg
    rec_text = (
        f"Change to weights=({w[0]},{w[1]},{w[2]}), iou_thr={io}, conf_type={ct} "
        f"-- it beats current (mean {current_mean:.4f}) with mean {np.mean(results[recommendation_cfg]):.4f} ({reason})."
    )

stable = sorted(ranked, key=lambda x: np.std(x[1]))[:5]
print("\n=== TOP 5 MOST STABLE ===")
for rank, (cfg, vals) in enumerate(stable, 1):
    print(f"  #{rank} {cfg}: mean={np.mean(vals):.4f} std={np.std(vals):.4f}")
print(f"\n=== RECOMMENDATION ===\n{rec_text}\n")

# Save outputs
results_out = {}
for (wts, iou, ct), fold_vals in results.items():
    k = f"wts=({wts[0]},{wts[1]},{wts[2]})_iou={iou}_conf={ct}"
    results_out[k] = {f"fold_{i}": round(v, 6) for i, v in enumerate(fold_vals)}

summary = {
    "total_configs": len(configs),
    "total_evaluations": len(configs) * n_folds,
    "n_folds": n_folds,
    "fold_sizes": [len(f) for f in folds],
    "config_search_space": {"weights": WEIGHTS, "iou_thr": IOU_THR, "conf_type": CONF_TYPES},
    "ranked": [
        {
            "config": f"wts=({w[0]},{w[1]},{w[2]})_iou={io}_conf={ct}",
            "mean_ap50": round(float(np.mean(vals)), 6),
            "std_ap50": round(float(np.std(vals)), 6),
            "min_ap50": round(float(min(vals)), 6),
            "fold_values": [round(v, 6) for v in vals],
        }
        for (w, io, ct), vals in ranked
    ],
    "top5_stable": [
        {
            "config": f"wts=({w[0]},{w[1]},{w[2]})_iou={io}_conf={ct}",
            "mean_ap50": round(float(np.mean(vals)), 6),
            "std_ap50": round(float(np.std(vals)), 6),
        }
        for (w, io, ct), vals in stable
    ],
    "current_config": {
        "weights": (2, 2, 1), "iou_thr": 0.85, "conf_type": "avg",
        "mean_ap50": round(current_mean, 6),
        "fold_values": [round(v, 6) for v in current_ap],
    },
    "recommendation": rec_text,
}

with open(OUT_DIR / "wbf_3src_5fold_results.json", "w") as f:
    json.dump(results_out, f, indent=2)
with open(OUT_DIR / "wbf_3src_5fold_summary.json", "w") as f:
    json.dump(summary, f, indent=2)

print(f"Saved: {OUT_DIR / 'wbf_3src_5fold_results.json'}")
print(f"Saved: {OUT_DIR / 'wbf_3src_5fold_summary.json'}")
