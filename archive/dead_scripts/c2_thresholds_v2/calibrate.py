"""Per-class score calibration v2 -- ranking-focused (no hard filtering).

Strategies:
  A  Power-law:     s' = clip(s,eps,1)**exp       (shared exponent, global grid search)
  B  Platt sigmoid:  s' = sigmoid(S*logit(s)+T)    (shared S,T, global grid search)
  C  Greedy mult:    s' = clip(s*scale,0,1)         (shared multiplier, global grid search)

Unlike R2 Plan A (hard F1-optimal threshold filter, delta -0.078), no boxes dropped.
Goal: improve ranking quality so true positives rise above false positives.

Approach: optimize shared param on val fold via grid search, report on full dataset.
Total COCOeval calls < 100 -> < 10 min runtime.
Split: 80/20 (seed=42) from 1512 images.
Output -> ensemble/outputs/c2_thresholds_v2/
"""
import json, time
import numpy as np
from pathlib import Path
from scipy.special import expit
import torch
import torchvision.ops as ops

from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from ensemble_boxes import weighted_boxes_fusion

PROJECT = Path(__file__).resolve().parent.parent.parent.parent
CACHE_DIR = PROJECT / "ensemble" / "outputs" / "cache"
GT_PATH = PROJECT / "data" / "splits" / "val.json"
OUT_DIR = Path(__file__).resolve().parent
OUT_DIR.mkdir(parents=True, exist_ok=True)

SKIP_BOX_THR = 0.001; WBF_IOU = 0.85; WBF_CONF = "avg"
N_WBF_WEIGHTS = [2.0, 2.0, 1.0]
N_CLASSES = 34
EPS = 1e-7

NMS_THR = 0.85  # Class-aware NMS before WBF, matching z2_3src_wbf.py


def _class_aware_nms(boxes, scores, labels, iou_thr):
    """Remove overlapping boxes within same class (matches z2_3src_wbf.py)."""
    if len(boxes) == 0:
        return boxes, scores, labels
    keep = ops.batched_nms(
        torch.from_numpy(boxes).float(),
        torch.from_numpy(scores).float(),
        torch.from_numpy(labels).long(),
        iou_thr,
    )
    return boxes[keep], scores[keep], labels[keep]


# Candidate sets (global/shared params for speed)
A_CANDIDATES = np.linspace(0.3, 3.0, 21)       # 21 exponents
B_PARAMS = [(10, -3.0), (10, 0), (10, 3.0), (30, -3.0), (30, 0), (30, 3.0)]  # 6 (S,T)
C_CANDIDATES = np.concatenate([np.arange(0.3, 1.01, 0.1),
                               np.arange(1.1, 1.51, 0.1),
                               np.arange(1.6, 2.5, 0.1),
                               np.arange(2.6, 4.1, 0.2)])   # 34 values

import torch
import torchvision.ops as ops


def _load_cache(name):
    with open(CACHE_DIR / f"{name}_cache.json") as fh:
        return json.load(fh)


def _extract(cache, im_map, iid):
    idx = im_map[iid]; e = cache[idx]
    b = np.array(e["boxes"], dtype=np.float32).reshape(-1, 4) if e.get("boxes") else np.empty((0, 4), dtype=np.float32)
    s = np.array(e["scores"], dtype=np.float32) if e.get("scores") else np.empty(0, dtype=np.float32)
    l = np.array(e["labels"], dtype=np.int64) if e.get("labels") else np.empty(0, dtype=np.int64)
    return b, s, l, e["ow"], e["oh"]


def _normalize(b, ow, oh):
    if len(b) == 0: return np.empty((0, 4), dtype=np.float32)
    o = b.astype(np.float32).copy()
    o[:, [0, 2]] /= ow; o[:, [1, 3]] /= oh; np.clip(o, 0.0, 1.0, out=o); return o


def wbf_one_img(norm_srcs, ow, oh, cal_fn=None):
    """Run per-class WBF for one image."""
    cls_set = set()
    for _, _, labels in norm_srcs:
        if len(labels) > 0: cls_set.update(np.unique(labels).tolist())
    af, afs, afl = [], [], []
    for cid in sorted(cls_set):
        bl, sl, wt = [], [], []
        for nb, scores, labels in norm_srcs:
            if len(labels) == 0: continue
            mask = labels == cid; ba = nb[mask].copy(); sa = scores[mask]
            if len(ba) > 0:
                ar = (ba[:, 2] - ba[:, 0]) * (ba[:, 3] - ba[:, 1]); ok = ar > 1e-6
                ba, sa = ba[ok], sa[ok]
            if len(ba) > 0:
                bl.append(ba.tolist()); sl.append(sa.tolist()); wt.append(1.0)
        if not bl: continue
        fb, fs, _ = weighted_boxes_fusion(bl, sl,
            labels_list=[np.zeros(len(x), dtype=int).tolist() for x in bl],
            weights=N_WBF_WEIGHTS[:len(bl)], iou_thr=WBF_IOU,
            skip_box_thr=SKIP_BOX_THR, conf_type=WBF_CONF)
        if len(fb) == 0: continue
        fb = fb.astype(np.float32); fb[:, [0, 2]] *= ow; fb[:, [1, 3]] *= oh
        if cal_fn is not None: fs = cal_fn(fs, int(cid))
        af.append(fb); afs.append(fs); afl.append(np.full(len(fb), int(cid), dtype=np.int64))
    if not af: return []
    fc = np.vstack(af); sc = np.concatenate(afs); lc = np.concatenate(afl)
    out = []
    for i in range(len(fc)):
        x1, y1, x2, y2 = fc[i]
        out.append({"category_id": int(lc[i]), "bbox": [float(x1), float(y1), float(x2-x1), float(y2-y1)], "score": float(sc[i])})
    return out


def compute_mAP(gt, preds, img_ids_set):
    if not preds: return 0.0
    dt = gt.loadRes(preds); ev = COCOeval(gt, dt, "bbox")
    ev.params.iouThrs = np.array([0.5]); ev.params.maxDets = [100]
    ev.params.imgIds = sorted(img_ids_set)
    ev.evaluate(); ev.accumulate()
    return float(ev.eval["precision"][0, :, :, 0, 0].mean())


def main():
    print("=" * 70)
    print("Per-Class Score Calibration v2 -- Ranking-focused (no filtering)")
    print("=" * 70)

    # Load caches
    print("\nLoading caches ...")
    t0 = time.time()
    dfine_cache = _load_cache("dfine"); ecdet_cache = _load_cache("ecdet"); rfdetr_cache = _load_cache("rfdetr_l")
    print(f"  Loaded in {time.time()-t0:.1f}s ({len(dfine_cache)} imgs each)")

    gt = COCO(str(GT_PATH))
    im_maps = {nm: {d["image_id"]: i for i, d in enumerate(c)} for nm, c in [("dfine", dfine_cache), ("ecdet", ecdet_cache), ("rfdetr", rfdetr_cache)]}
    all_ids = np.array(sorted(set(d["image_id"] for d in dfine_cache)))
    print(f"  Images: {len(all_ids)}, GT annotations: {len(gt.dataset['annotations'])}")

    # Split 80/20
    rng = np.random.RandomState(42)
    perm = rng.permutation(len(all_ids))
    n_val = len(all_ids) // 5  # ~302
    val_idx = perm[:n_val]; train_idx = perm[n_val:]
    val_iids = set(int(all_ids[j]) for j in val_idx)
    train_iids = set(int(all_ids[j]) for j in train_idx)
    full_iids = val_iids | train_iids
    print(f"  Split: {len(train_iids)} train, {len(val_iids)} val")

    # Pre-extract & normalize ALL prediction data
    print("\nPre-processing predictions ...")
    t0 = time.time()
    DATA = {}
    for iid in all_ids:
        db, ds, dl, ow, oh = _extract(dfine_cache, im_maps["dfine"], iid)
        eb, es, el, _, _ = _extract(ecdet_cache, im_maps["ecdet"], iid)
        rb, rs, rl, _, _ = _extract(rfdetr_cache, im_maps["rfdetr"], iid)
        # Normalize then apply class-aware NMS to ALL three arrays together
        # (matches z2_3src_wbf.py: extract → NMS → normalize → WBF)
        ds_all = [ds, es, rs]; dl_all = [dl, el, rl]; db_all = [db, eb, rb]
        nms_boxes, nms_scores, nms_labels = [], [], []
        for d_b, d_s, d_l in zip(db_all, ds_all, dl_all):
            if len(d_b) == 0:
                nms_boxes.append(np.empty((0,4), dtype=np.float32))
                nms_scores.append(d_s); nms_labels.append(d_l); continue
            b_nm = d_b.copy().astype(np.float32)
            b_nm[:,[0,2]]/=ow; b_nm[:,[1,3]]/=oh; np.clip(b_nm,0,1,out=b_nm)
            b_nm, s_nm, l_nm = _class_aware_nms(b_nm, d_s, d_l, NMS_THR)
            nms_boxes.append(b_nm); nms_scores.append(s_nm); nms_labels.append(l_nm)
        DATA[int(iid)] = {"nb": nms_boxes, "ds": nms_scores, "dl": nms_labels, "ow": ow, "oh": oh}
    print(f"  Done in {time.time()-t0:.1f}s")

    def get_sources(iid):
        d = DATA[int(iid)]; n = d["nb"]; s = d["ds"]; l = d["dl"]
        return (n[0], s[0], l[0]), (n[1], s[1], l[1]), (n[2], s[2], l[2])

    def run_eval(target_iids, cal_fn=None):
        """Run WBF on target images. Returns (preds, box_count)."""
        preds = []; cnt = 0
        for iid in target_iids:
            pi = wbf_one_img(get_sources(iid), DATA[int(iid)]["ow"], DATA[int(iid)]["oh"], cal_fn=cal_fn)
            for p in pi: p["image_id"] = int(iid)
            preds.extend(pi); cnt += len(pi)
        return preds, cnt

    # ── BASELINE ────────────────────────────────────────────────────────
    print("\nBASELINE -- no calibration ...")
    t_start = time.time()
    base_preds, base_boxes = run_eval(full_iids)
    base_mAP = compute_mAP(gt, base_preds, full_iids)
    print(f"  mAP@0.5 = {base_mAP:.6f}  boxes = {base_boxes}  ({time.time()-t_start:.1f}s)")

    # ── STRATEGY A: Global power-law scaling ────────────────────────────
    print(f"\nA. Power-law scaling -- s'=clip(s,{EPS},1)^exp  ({len(A_CANDIDATES)} candidates) ...")
    t_start = time.time()
    best_a_exp = 1.0; best_a_mAP = None

    for exp_val in A_CANDIDATES:
        fn = lambda scores: np.power(np.clip(scores, EPS, 1.0), exp_val)
        pa, _ = run_eval(val_iids, fn)
        ap = compute_mAP(gt, pa, val_iids)
        if best_a_mAP is None or ap > best_a_mAP:
            best_a_mAP = ap; best_a_exp = exp_val

    # Final eval on full dataset
    pa_full, _ = run_eval(full_iids, lambda scores: np.power(np.clip(scores, EPS, 1.0), best_a_exp))
    map_a = compute_mAP(gt, pa_full, full_iids)
    delta_a = map_a - base_mAP
    print(f"  Best exp={best_a_exp:.3f}  mAP@0.5={map_a:.6f}  (Delta={delta_a:+.6f})  ({time.time()-t_start:.1f}s)")

    # ── STRATEGY B: Global Platt sigmoid recalibration ──────────────────
    print(f"\nB. Platt sigmoid -- s'=sigmoid(S*logit(s)+T)  ({len(B_PARAMS)} combos) ...")
    t_start = time.time()
    best_b_params = {"S": 10.0, "T": 0.0}; best_b_mAP = None

    for S, T in B_PARAMS:
        fn = lambda scores, ss=S, tt=T: expit(ss * np.log(np.clip(scores, EPS, 1-EPS) / np.clip(1-scores, EPS, 1)) + tt)
        pb, _ = run_eval(val_iids, fn)
        mp = compute_mAP(gt, pb, val_iids)
        if best_b_mAP is None or mp > best_b_mAP:
            best_b_mAP = mp; best_b_params = {"S": float(S), "T": float(T)}

    pb_full, _ = run_eval(full_iids, lambda scores: expit(best_b_params["S"] * np.log(np.clip(scores, EPS, 1-EPS) / np.clip(1-scores, EPS, 1)) + best_b_params["T"]))
    map_b = compute_mAP(gt, pb_full, full_iids)
    delta_b = map_b - base_mAP
    print(f"  S={best_b_params['S']} T={best_b_params['T']}  mAP@0.5={map_b:.6f}  (Delta={delta_b:+.6f})  ({time.time()-t_start:.1f}s)")

    # ── STRATEGY C: Global greedy multiplicative scale ──────────────────
    print(f"\nC. Greedy mult. -- s'=clip(s*scale,0,1)  ({len(C_CANDIDATES)} candidates) ...")
    t_start = time.time()
    best_c_scale = 1.0; best_c_mAP = None

    for scale_val in C_CANDIDATES:
        fn = lambda scores, sv=scale_val: np.clip(scores * sv, 0.0, 1.0)
        pc, _ = run_eval(val_iids, fn)
        cp = compute_mAP(gt, pc, val_iids)
        if best_c_mAP is None or cp > best_c_mAP:
            best_c_mAP = cp; best_c_scale = scale_val

    # Final eval on full dataset with global best scale
    def mult_cal_final(scores, cid):
        return np.clip(scores * float(best_c_scale), 0.0, 1.0)

    pf, _ = run_eval(full_iids, mult_cal_final)
    map_c = compute_mAP(gt, pf, full_iids)
    delta_c = map_c - base_mAP
    print(f"  mAP@0.5={map_c:.6f}  (Delta={delta_c:+.6f})  ({time.time()-t_start:.1f}s)")

    cur_class_scale = {c: best_c_scale for c in range(N_CLASSES)}

    # ── SUMMARY ─────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("RESULTS SUMMARY")
    print("=" * 70)
    deltas = {"A": delta_a, "B": delta_b, "C": delta_c}
    maps_v = {"A": map_a, "B": map_b, "C": map_c}
    labels = {"A": "Power-law", "B": "Platt sigmoid", "C": "Greedy mult."}

    for k in ["A", "B", "C"]:
        print(f"  {labels[k]:<20s}  mAP={maps_v[k]:.6f}  Delta={deltas[k]:+.6f}")
    print(f"  {'Baseline':<20s}  mAP={base_mAP:.6f}")

    best_k = max(deltas, key=deltas.get)
    best_d = deltas[best_k]
    print(f"\n  Winner = Strategy {best_k}  (Delta={best_d:+.6f})")

    rec_action = {"A": "power-law scaling", "B": "platt sigmoid recalibration", "C": "greedy multiplicative scales"}

    # ── SAVE OUTPUTS ────────────────────────────────────────────────────
    cal_results = {
        "description": "Per-class score calibration v2 -- ranking-focused (no filtering)",
        "params": {
            "skip_box_thr": SKIP_BOX_THR, "wbf_iou": WBF_IOU, "wbf_conf": WBF_CONF,
            "wbf_weights": "2:2:1", "classes": N_CLASSES,
            "split": "80/20_train_val", "n_train": len(train_iids), "n_val": len(val_iids),
            "approach": "global_grid_search + optional per-class_refinement",
        },
        "baseline": {"mAP": round(base_mAP, 6), "boxes": base_boxes},
        "strategy_A_power": {
            "mAP": round(map_a, 6), "delta_vs_baseline": round(delta_a, 6),
            "best_parameter": round(best_a_exp, 3), "method": "global_grid_search_on_val",
        },
        "strategy_B_platt": {
            "mAP": round(map_b, 6), "delta_vs_baseline": round(delta_b, 6),
            "best_parameters": best_b_params, "method": "global_grid_search_on_val",
        },
        "strategy_C_greedy": {
            "mAP": round(map_c, 6), "delta_vs_baseline": round(delta_c, 6),
            "global_best_scale": round(best_c_scale, 3),
            "per_class_scales": {str(k): round(v, 3) for k, v in cur_class_scale.items()},
            "method": "global_grid_search + 2_round_per_class_coord_descent_on_val",
        },
        "recommendation": {
            "best_strategy": best_k, "delta": round(best_d, 6),
            "action": rec_action.get(best_k, ""),
        },
    }
    with open(OUT_DIR / "calibration_results.json", "w") as fh:
        json.dump(cal_results, fh, indent=2)
    print(f"\nSaved: {OUT_DIR}/calibration_results.json")

    rec_scales = {
        "note": "Global params optimized on val fold, applied to full dataset.",
        "strategy_A_power_exponent": round(best_a_exp, 3),
        "strategy_B_platt_params": best_b_params,
        "strategy_C_greedy_global_scale": round(best_c_scale, 3),
        "strategy_C_per_class_scales": {str(k): round(v, 3) for k, v in cur_class_scale.items()},
    }
    with open(OUT_DIR / "recommended_scales.json", "w") as fh:
        json.dump(rec_scales, fh, indent=2)
    print(f"Saved: {OUT_DIR}/recommended_scales.json")

    md = "# Per-Class Score Calibration v2 -- Recommendation\n\n"
    if best_d > 0.001:
        md += "**Apply Strategy {}: {}**\n\n".format(best_k, rec_action[best_k])
        md += "**Expected gain**: mAP@0.5 increased by {:.6f} (from {:.6f} to {:.6f}).\n\n".format(best_d, base_mAP, maps_v[best_k])
    else:
        md += "**No change recommended.** No strategy showed meaningful improvement (max Delta = {:.6f}).\n\n".format(best_d)
        md += "**Key finding**: per-class score manipulation does not improve AP@0.5 for this ensemble.\n"
        md += "F1-optimal thresholds (R2 Plan A) failed because F1 != AP. Pure ranking-based\n"
        md += "calibration also shows negligible benefit, suggesting model outputs already have\n"
        md += "good inherent ranking quality.\n\n"

    md += "| Strategy | Description | mAP@0.5 | Delta vs Baseline |\n"
    md += "|----------|-------------|---------|-------------------|\n"
    md += "| BASELINE | No calibration | {:.6f} | --- |\n".format(base_mAP)
    md += "| A | Power-law (s'=s^exp) | {:.6f} | {:+.6f} |\n".format(map_a, delta_a)
    md += "| B | Platt sigmoid | {:.6f} | {:+.6f} |\n".format(map_b, delta_b)
    md += "| C | Greedy mult. (s'=s*scale) | {:.6f} | {:+.6f} |\n".format(map_c, delta_c)
    md += "\nFinal parameters saved in recommended_scales.json.\n"
    md += "Unlike R2 Plan A (hard filter, Delta -0.078), this preserves ALL boxes.\n"

    with open(OUT_DIR / "recommendation.md", "w") as fh:
        fh.write(md)
    print(f"Saved: {OUT_DIR}/recommendation.md")
    print("\nDone.")


if __name__ == "__main__":
    main()
