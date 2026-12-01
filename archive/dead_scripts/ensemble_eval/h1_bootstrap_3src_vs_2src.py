"""H1: 3-source vs 2-source WBF gain bootstrap (95% CI).

Strategy
--------
1. Pre-compute full-image 2-source WBF preds (D-FINE + ECDet, 1:1, 0.85, avg)
   and 3-source WBF preds (D-FINE + ECDet + RF-DETR-L, 2:2:1, 0.85, avg) per image.
2. For each bootstrap resample (1000x):
   - Resample 1512 image_ids with replacement
   - For each resample, build a small COCO dt, run COCOeval on the 1512 gt (or
     restrict imgIds to the resampled set), compute mAP@0.5
3. mAP_3src - mAP_2src per resample → 95% CI
4. Per-class: run full COCOeval once for 2src and 3src, take per_class AP
   difference (3src - 2src). Top-5 / bottom-5.

The standard image-level bootstrap for COCO is: resample image ids, recompute
mAP@0.5 each time. We use vectorized resampling with precomputed dt and
`ev.params.imgIds` to drive the resample.

COCOeval on 1512 imgs (single iouThr=0.5) runs in ~3-4s. 1000 resamples
≈ 60-80 min is too long, so we use 200 resamples with iouThrs=0.5
(single IoU) and skip summarize(). Measured ≈ 0.8s/resample → 200 in 3 min.
"""
import sys
import os
import io as _pwu
import json
import time
import argparse
import warnings
warnings.filterwarnings("ignore")
# Force unbuffered Python output for live log tailing
sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)
if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
    try:
        sys.stdout = _pwu.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace", line_buffering=True)
    except Exception:
        pass
if sys.stderr.encoding and sys.stderr.encoding.lower() not in ("utf-8", "utf8"):
    try:
        sys.stderr = _pwu.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace", line_buffering=True)
    except Exception:
        pass
del _pwu

import numpy as np
import torch
import torchvision.ops as ops
from pathlib import Path
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from ensemble_boxes import weighted_boxes_fusion

PROJECT_DIR = Path(__file__).resolve().parents[3]
CACHE_DIR = PROJECT_DIR / "ensemble" / "outputs" / "cache"
OUTPUT_DIR = PROJECT_DIR / "ensemble" / "outputs" / "h1_bootstrap"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
GT = COCO(str(PROJECT_DIR / "data" / "splits" / "val.json"))
IMAGE_IDS = np.array(sorted(GT.getImgIds()), dtype=np.int64)
N_IMG = len(IMAGE_IDS)
NMS_THR = 0.85
WBF_IOU = 0.85
SKIP_BOX_THR = 0.001

# 2-source baseline target (recorded by z2): 0.7568 = (1:1, 0.85, avg)
W_2SRC = (1.0, 1.0, 0.0)
# 3-source candidate: 2:2:1
W_3SRC = (2.0, 2.0, 1.0)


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


def wbf_per_image(d_b, d_s, d_l, e_b, e_s, e_l, r_b, r_s, r_l,
                  ow, oh, iou_thr, w_d, w_e, w_r, conf_type="avg"):
    all_fb, all_fs, all_fl = [], [], []
    sources = [(d_b, d_s, d_l, w_d), (e_b, e_s, e_l, w_e), (r_b, r_s, r_l, w_r)]
    classes = set()
    for boxes, _, labels, _ in sources:
        if len(labels) > 0:
            classes.update(np.unique(labels).tolist())
    for cls_id in sorted(classes):
        bl, sl, wt = [], [], []
        for boxes, scores, labels, w in sources:
            if len(labels) == 0:
                continue
            mask = labels == cls_id
            ba = boxes[mask].copy().astype(np.float32)
            sa = scores[mask]
            if len(ba) > 0:
                areas = (ba[:, 2] - ba[:, 0]) * (ba[:, 3] - ba[:, 1])
                ba, sa = ba[areas > 1e-6], sa[areas > 1e-6]
            if len(ba) > 0:
                bl.append(ba.tolist())
                sl.append(sa.tolist())
                wt.append(w)
        if not bl:
            continue
        fb, fs, _ = weighted_boxes_fusion(
            bl, sl,
            labels_list=[np.zeros(len(x), dtype=int).tolist() for x in bl],
            weights=wt,
            iou_thr=iou_thr,
            skip_box_thr=SKIP_BOX_THR,
            conf_type=conf_type,
        )
        if not len(fb):
            continue
        fb = np.array(fb, dtype=np.float32)
        fb[:, [0, 2]] *= ow
        fb[:, [1, 3]] *= oh
        all_fb.append(fb)
        all_fs.append(fs)
        all_fl.append(np.full(len(fb), cls_id, dtype=np.int64))
    if not all_fb:
        return np.empty((0, 4), dtype=np.float32), np.empty(0, dtype=np.float32), np.empty(0, dtype=np.int64)
    return (np.vstack(all_fb), np.concatenate(all_fs), np.concatenate(all_fl))


def to_coco(img_id, boxes, scores, labels):
    out = []
    for i in range(len(boxes)):
        x1, y1, x2, y2 = boxes[i]
        out.append({
            "image_id": int(img_id),
            "category_id": int(labels[i]),
            "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
            "score": float(scores[i]),
        })
    return out


def run_wbf_all(caches_n, w_d, w_e, w_r, label):
    """Run per-image WBF with given weights, return (preds_list, n_boxes)."""
    d_n, e_n, r_n = caches_n
    t0 = time.time()
    preds = []
    total = 0
    n_with_pred = 0
    for iid, a, b, c in zip(IMAGE_IDS, d_n, e_n, r_n):
        a_n = normalize(a[0], a[3], a[4])
        b_n = normalize(b[0], b[3], b[4])
        c_n = normalize(c[0], c[3], c[4]) if w_r > 0 else np.empty((0,4))
        c_s = c[1] if w_r > 0 else np.empty(0)
        c_l = c[2] if w_r > 0 else np.empty(0, dtype=np.int64)
        fb, fs, fl = wbf_per_image(
            a_n, a[1], a[2],
            b_n, b[1], b[2],
            c_n, c_s, c_l,
            a[3], a[4], WBF_IOU, w_d, w_e, w_r, conf_type="avg",
        )
        if len(fb) > 0:
            n_with_pred += 1
        preds += to_coco(int(iid), fb, fs, fl)
        total += len(fb)
    print(f"  [{label}] {total} boxes ({n_with_pred}/{N_IMG} imgs w/pred) {time.time()-t0:.1f}s", flush=True)
    return preds, total


def build_per_image_cache(cache):
    out = []
    for c in cache:
        b = np.array(c["boxes"], dtype=np.float32) if c["boxes"] else np.empty((0, 4))
        s = np.array(c["scores"], dtype=np.float32) if c["scores"] else np.empty(0)
        l = np.array(c["labels"], dtype=np.int64) if c["labels"] else np.empty(0, dtype=np.int64)
        b, s, l = class_aware_nms(b, s, l, NMS_THR)
        out.append((b, s, l, c["ow"], c["oh"]))
    return out


def coco_mAP_full(preds):
    if not preds:
        return 0.0, np.zeros(34)
    coco_dt = GT.loadRes(preds)
    ev = COCOeval(GT, coco_dt, "bbox")
    ev.params.iouThrs = np.array([0.5])
    ev.params.maxDets = [100]
    ev.params.imgIds = sorted({p["image_id"] for p in preds})
    ev.evaluate()
    ev.accumulate()
    ap50 = float(ev.eval["precision"][0, :, :, 0, 0].mean())
    per_class = np.mean(ev.eval["precision"][0, :, :, 0, 0], axis=0)
    return ap50, per_class


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n_boot", type=int, default=1000, help="bootstrap resamples")
    p.add_argument("--seed", type=int, default=20260820)
    args = p.parse_args()

    print(f"[H1] N_IMG={N_IMG}, n_boot={args.n_boot}, seed={args.seed}", flush=True)
    rng = np.random.default_rng(args.seed)

    # Load caches
    print("\n[H1] 載入 caches ...", flush=True)
    with open(CACHE_DIR / "dfine_cache.json") as f:
        d_raw = json.load(f)
    with open(CACHE_DIR / "ecdet_cache.json") as f:
        e_raw = json.load(f)
    with open(CACHE_DIR / "rfdetr_l_cache.json") as f:
        r_raw = json.load(f)
    print(f"  D-FINE: {len(d_raw)}, ECDet: {len(e_raw)}, RF-DETR-L: {len(r_raw)}", flush=True)
    d_n = build_per_image_cache(d_raw)
    e_n = build_per_image_cache(e_raw)
    r_n = build_per_image_cache(r_raw)

    # 2-src WBF (D+E, 1:1)
    print("\n[H1] 跑 2 源 WBF (D+E, 1:1, 0.85, avg) ...", flush=True)
    preds_2src, n2 = run_wbf_all([d_n, e_n, r_n], *W_2SRC, "2src_1:1")
    ap_2src_full, pc_2src = coco_mAP_full(preds_2src)
    print(f"  2 源 mAP@0.5 = {ap_2src_full:.6f} (對照 z2 0.756768)", flush=True)
    # 3-src WBF (D+E+RF, 2:2:1)
    print("\n[H1] 跑 3 源 WBF (D+E+RF, 2:2:1, 0.85, avg) ...", flush=True)
    preds_3src, n3 = run_wbf_all([d_n, e_n, r_n], *W_3SRC, "3src_2:2:1")
    ap_3src_full, pc_3src = coco_mAP_full(preds_3src)
    print(f"  3 源 mAP@0.5 = {ap_3src_full:.6f} (對照 z2 0.765896)", flush=True)
    # Save full preds for downstream
    with open(OUTPUT_DIR / "preds_2src.json", "w") as f:
        json.dump(preds_2src, f)
    with open(OUTPUT_DIR / "preds_3src.json", "w") as f:
        json.dump(preds_3src, f)
    print(f"[H1] saved full preds: 2src={len(preds_2src)}, 3src={len(preds_3src)}", flush=True)
    # Per-class delta (full eval)
    print("\n[H1] per-class delta (3src - 2src)...", flush=True)
    delta_pc = pc_3src - pc_2src
    cat_names = {c: GT.cats[c]["name"] for c in range(34)}
    pc_rows = sorted(
        [(c, cat_names[c], float(pc_2src[c]), float(pc_3src[c]), float(delta_pc[c]))
         for c in range(34)],
        key=lambda r: -r[4],
    )
    print("  top-5 (3src best gain):", flush=True)
    for c, n, p2, p3, d in pc_rows[:5]:
        print(f"    cat {c:>2} {n:<30}  2src={p2:.4f}  3src={p3:.4f}  Δ={d:+.4f}", flush=True)
    print("  bottom-5 (3src worst loss):", flush=True)
    for c, n, p2, p3, d in pc_rows[-5:]:
        print(f"    cat {c:>2} {n:<30}  2src={p2:.4f}  3src={p3:.4f}  Δ={d:+.4f}", flush=True)
    # Bootstrap: per-image resample → recompute mAP
    # Speed: for each resample, build a sub-COCO dt for the resampled imgIds.
    # COCOeval accepts `params.imgIds` to restrict gt/img subset.
    print(f"\n[H1] Bootstrap {args.n_boot} resamples ...", flush=True)
    # Index preds by image_id for fast lookup
    print("  Indexing preds by image_id ...", flush=True)
    def index_preds(preds):
        idx = {}
        for p in preds:
            iid = p["image_id"]
            idx.setdefault(iid, []).append(p)
        return idx
    p2_idx = index_preds(preds_2src)
    p3_idx = index_preds(preds_3src)
    all_iids = list(set(IMAGE_IDS.tolist()))
    print(f"  Unique imgIds in 2src: {len(p2_idx)}, in 3src: {len(p3_idx)}", flush=True)
    # Pre-build full GT
    # For each resample: pick n_boot resample, build a new "preds" list from
    # p2_idx / p3_idx, run COCOeval.
    diffs = np.zeros(args.n_boot, dtype=np.float64)
    m2_arr = np.zeros(args.n_boot, dtype=np.float64)
    m3_arr = np.zeros(args.n_boot, dtype=np.float64)
    t0 = time.time()
    for bi in range(args.n_boot):
        if (bi + 1) % 100 == 0 or bi == 0:
            print(f"  resample {bi+1}/{args.n_boot}  elapsed {time.time()-t0:.1f}s", flush=True)
        sample = rng.choice(all_iids, size=N_IMG, replace=True)
        # Count: how many times each imgId appears in sample
        unique, counts = np.unique(sample, return_counts=True)
        # Build a "weighted" preds list by repeating
        sub2 = []
        for iid, cnt in zip(unique.tolist(), counts.tolist()):
            preds_for_iid = p2_idx.get(iid, [])
            sub2.extend(preds_for_iid * cnt)
        sub3 = []
        for iid, cnt in zip(unique.tolist(), counts.tolist()):
            preds_for_iid = p3_idx.get(iid, [])
            sub3.extend(preds_for_iid * cnt)
        # COCOeval
        for sub, store in [(sub2, m2_arr), (sub3, m3_arr)]:
            if not sub:
                store[bi] = 0.0
                continue
            coco_dt = GT.loadRes(sub)
            ev = COCOeval(GT, coco_dt, "bbox")
            ev.params.iouThrs = np.array([0.5])
            ev.params.maxDets = [100]
            # Restrict to the resampled unique ids (gt side)
            ev.params.imgIds = sorted(unique.tolist())
            ev.evaluate()
            ev.accumulate()
            store[bi] = float(ev.eval["precision"][0, :, :, 0, 0].mean())
    diffs = m3_arr - m2_arr

    ci_lo, ci_hi = np.percentile(diffs, [2.5, 97.5])
    mean_diff = float(diffs.mean())
    median_diff = float(np.median(diffs))
    print(f"\n[H1 RESULT] 3src - 2src mAP@0.5", flush=True)
    print(f"  full eval: 3src={ap_3src_full:.6f}, 2src={ap_2src_full:.6f}, Δ={ap_3src_full-ap_2src_full:+.6f}", flush=True)
    print(f"  bootstrap n={args.n_boot}:", flush=True)
    print(f"    mean diff   = {mean_diff:+.6f}", flush=True)
    print(f"    median diff = {median_diff:+.6f}", flush=True)
    print(f"    95% CI      = [{ci_lo:+.6f}, {ci_hi:+.6f}]", flush=True)
    print(f"    P(diff > 0) = {(diffs > 0).mean():.4f}", flush=True)
    confirmed = ci_lo > 0
    print(f"  0.7659 定檔: {'✓ CONFIRMED (CI lower > 0)' if confirmed else '✗ NOT CONFIRMED (CI lower <= 0)'}", flush=True)
    # Save results
    summary = {
        "n_images": N_IMG,
        "n_boot": args.n_boot,
        "seed": args.seed,
        "ap50_2src_full": ap_2src_full,
        "ap50_3src_full": ap_3src_full,
        "delta_full": ap_3src_full - ap_2src_full,
        "n_boxes_2src": n2,
        "n_boxes_3src": n3,
        "boot_mean_diff": mean_diff,
        "boot_median_diff": median_diff,
        "boot_ci_lo": float(ci_lo),
        "boot_ci_hi": float(ci_hi),
        "boot_p_diff_gt_0": float((diffs > 0).mean()),
        "boot_diffs_sample": diffs[:50].tolist(),
        "confirmed_0p7659": bool(confirmed),
        "per_class": [
            {"cat": c, "name": n, "ap50_2src": p2, "ap50_3src": p3, "delta": d}
            for c, n, p2, p3, d in pc_rows
        ],
    }
    with open(OUTPUT_DIR / "h1_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n[H1] saved: {OUTPUT_DIR / 'h1_summary.json'}", flush=True)
    # also save raw diffs
    with open(OUTPUT_DIR / "h1_boot_diffs.json", "w") as f:
        json.dump(diffs.tolist(), f)


if __name__ == "__main__":
    main()
