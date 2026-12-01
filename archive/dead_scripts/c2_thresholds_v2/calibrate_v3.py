"""Per-Class Score Calibration v2 — ranking-focused (no hard filtering).

Strategies:
  A  Power-law:     s' = clip(s,eps,1)**exp       (global grid search)
  B  Platt sigmoid:  s' = sigmoid(S*logit(s)+T)    (global grid search)
  C  Greedy mult:    s' = clip(s*scale,0,1)         (global grid search + coord-descent)

Unlike R2 Plan A (hard F1-optimal threshold filter, delta -0.078), no boxes dropped.
Goal: improve ranking quality so true positives rise above false positives.
Approach: optimize shared param on val fold, report on full dataset.
Output -> ensemble/outputs/c2_thresholds_v2/
"""
import json
import time
import numpy as np
from pathlib import Path
from scipy.special import expit

from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from ensemble_boxes import weighted_boxes_fusion

PROJECT = Path(__file__).resolve().parent.parent.parent.parent
CACHE_DIR = PROJECT / "ensemble" / "outputs" / "cache"
GT_PATH = PROJECT / "data" / "splits" / "val.json"
OUT_DIR = Path(__file__).resolve().parent
OUT_DIR.mkdir(parents=True, exist_ok=True)

SKIP_BOX_THR = 0.001
WBF_IOU = 0.85
WBF_CONF = "avg"
N_WBF_WEIGHTS = [2.0, 2.0, 1.0]
N_CLASSES = 34
EPS = 1e-7

A_CANDIDATES = np.linspace(0.3, 3.0, 21)
B_PARAMS = [(10, -3.0), (10, 0), (10, 3.0), (30, -3.0), (30, 0), (30, 3.0)]
C_CANDIDATES = np.concatenate([np.arange(0.3, 1.01, 0.1),
                               np.arange(1.1, 1.51, 0.1),
                               np.arange(1.6, 2.5, 0.1),
                               np.arange(2.6, 4.1, 0.2)])


def _load_cache(name):
    with open(CACHE_DIR / f"{name}_cache.json") as fh:
        return json.load(fh)


def _norm(boxes, ow, oh):
    """Normalize boxes to [0,1]. Returns new array."""
    if len(boxes) == 0:
        return np.empty((0, 4), dtype=np.float32)
    out = boxes.astype(np.float32).copy()
    out[:, [0, 2]] /= ow
    out[:, [1, 3]] /= oh
    np.clip(out, 0.0, 1.0, out=out)
    return out


def wbf_one_img(srcs, ow, oh, cal_fn=None):
    """Run per-class WBF. cal_fn(scores_arr, class_id) -> calibrated array."""
    cls_set = set()
    for _, _, labs in srcs:
        if len(labs) > 0:
            cls_set.update(np.unique(labs).tolist())

    af, afs, afl = [], [], []
    for cid in sorted(cls_set):
        bl, sl, wt = [], [], []
        for nb, scores, labs in srcs:
            if len(labs) == 0:
                continue
            mask = labs == cid
            ba = nb[mask].copy()
            sa = scores[mask]
            if len(ba) > 0:
                areas = (ba[:, 2] - ba[:, 0]) * (ba[:, 3] - ba[:, 1])
                ok = areas > 1e-6
                ba, sa = ba[ok], sa[ok]
            if len(ba) > 0:
                bl.append(ba.tolist())
                sl.append(sa.tolist())
                wt.append(1.0)

        if not bl:
            continue

        fb, fs, _ = weighted_boxes_fusion(
            bl, sl,
            labels_list=[np.zeros(len(x), dtype=int).tolist() for x in bl],
            weights=N_WBF_WEIGHTS[:len(bl)],
            iou_thr=WBF_IOU, skip_box_thr=SKIP_BOX_THR, conf_type=WBF_CONF,
        )
        if len(fb) == 0:
            continue
        fb = fb.astype(np.float32)
        fb[:, [0, 2]] *= ow
        fb[:, [1, 3]] *= oh
        if cal_fn is not None:
            fs = cal_fn(fs, int(cid))
        af.append(fb)
        afs.append(fs)
        afl.append(np.full(len(fb), int(cid), dtype=np.int64))

    if not af:
        return []
    fc = np.vstack(af)
    sc = np.concatenate(afs)
    lc = np.concatenate(afl)
    out = []
    for i in range(len(fc)):
        x1, y1, x2, y2 = fc[i]
        out.append({
            "category_id": int(lc[i]),
            "bbox": [float(x1), float(y1), float(x2-x1), float(y2-y1)],
            "score": float(sc[i]),
        })
    return out


def compute_mAP(gt, preds, img_ids_set):
    """Compute mAP@0.5."""
    if not preds:
        return 0.0
    dt = gt.loadRes(preds)
    ev = COCOeval(gt, dt, "bbox")
    ev.params.iouThrs = np.array([0.5])
    ev.params.maxDets = [100]
    ev.params.imgIds = sorted(img_ids_set)
    ev.evaluate()
    ev.accumulate()
    return float(ev.eval["precision"][0, :, :, 0, 0].mean())


# --- main pipeline ---

def main():
    print("="*70)
    print("Per-Class Score Calibration v2 -- Ranking-focused (no filtering)")
    print("="*70)

    # Load caches
    print("\nLoading caches ...")
    t0 = time.time()
    dfine_c = _load_cache("dfine")
    ecdet_c = _load_cache("ecdet")
    rfdetr_c = _load_cache("rfdetr_l")
    print(f"  Loaded in {time.time()-t0:.1f}s ({len(dfine_c)} imgs each)")

    gt = COCO(str(GT_PATH))
    im_map = {nm: {d["image_id"]: i for i, d in enumerate(c)}
              for nm, c in [("dfine", dfine_c), ("ecdet", ecdet_c), ("rfdetr", rfdetr_c)]}
    aids = np.array(sorted(set(d["image_id"] for d in dfine_c)))
    print(f"  Images: {len(aids)}, GT annotations: {len(gt.dataset['annotations'])}")

    # Split 80/20
    rng = np.random.RandomState(42)
    perm = rng.permutation(len(aids))
    nv = len(aids) // 5  # ~302
    val_idx = perm[:nv]; train_idx = perm[nv:]
    val_iids = set(int(aids[j]) for j in val_idx)
    train_iids = set(int(aids[j]) for j in train_idx)
    full_iids = val_iids | train_iids
    print(f"  Split: {len(train_iids)} train, {len(val_iids)} val")

    # Pre-extract & normalize ALL prediction data
    print("\nPre-processing predictions ...")
    t0 = time.time()
    DATA = {}
    for iid in aids:
        # Extract all sources
        db = np.array(dfine_c[im_map["dfine"][iid]]["boxes"],
                      dtype=np.float32).reshape(-1,4) if dfine_c[im_map["dfine"][iid]].get("boxes") else np.empty((0,4))
        ds = np.array(dfine_c[im_map["dfine"][iid]]["scores"],
                      dtype=np.float32) if dfine_c[im_map["dfine"][iid]].get("scores") else np.empty(0)
        dl = np.array(dfine_c[im_map["dfine"][iid]]["labels"],
                      dtype=np.int64) if dfine_c[im_map["dfine"][iid]].get("labels") else np.empty(0)
        eb = np.array(ecdet_c[im_map["ecdet"][iid]]["boxes"],
                      dtype=np.float32).reshape(-1,4) if ecdet_c[im_map["ecdet"][iid]].get("boxes") else np.empty((0,4))
        es = np.array(ecdet_c[im_map["ecdet"][iid]]["scores"],
                      dtype=np.float32) if ecdet_c[im_map["ecdet"][iid]].get("scores") else np.empty(0)
        el = np.array(ecdet_c[im_map["ecdet"][iid]]["labels"],
                      dtype=np.int64) if ecdet_c[im_map["ecdet"][iid]].get("labels") else np.empty(0)
        rb = np.array(rfdetr_c[im_map["rfdetr"][iid]]["boxes"],
                      dtype=np.float32).reshape(-1,4) if rfdetr_c[im_map["rfdetr"][iid]].get("boxes") else np.empty((0,4))
        rs = np.array(rfdetr_c[im_map["rfdetr"][iid]]["scores"],
                      dtype=np.float32) if rfdetr_c[im_map["rfdetr"][iid]].get("scores") else np.empty(0)
        rl = np.array(rfdetr_c[im_map["rfdetr"][iid]]["labels"],
                      dtype=np.int64) if rfdetr_c[im_map["rfdetr"][iid]].get("labels") else np.empty(0)
        ow = dfine_c[im_map["dfine"][iid]]["ow"]
        oh = dfine_c[im_map["dfine"][iid]]["oh"]

        # Normalize (NEW arrays, no mutation of originals)
        nb = [_norm(db, ow, oh), _norm(eb, ow, oh), _norm(rb, ow, oh)]
        DATA[int(iid)] = {"nb": nb, "ds": [ds, es, rs], "dl": [dl, el, rl], "ow": ow, "oh": oh}
    print(f"  Done in {time.time()-t0:.1f}s ({(time.time()-t0)/len(aids)*1000:.0f}ms/img)")

    def get_sources(iid):
        d = DATA[int(iid)]; n = d["nb"]; s = d["ds"]; l = d["dl"]
        return (n[0], s[0], l[0]), (n[1], s[1], l[1]), (n[2], s[2], l[2])

    def run_eval(target_iids, cal_fn=None):
        """Run WBF on target images. Returns (preds, box_count)."""
        preds = []; cnt = 0
        for iid in target_iids:
            pi = wbf_one_img(get_sources(iid), DATA[int(iid)]["ow"], DATA[int(iid)]["oh"], cal_fn=cal_fn)
            for p in pi:
                p["image_id"] = int(iid)
            preds.extend(pi); cnt += len(pi)
        return preds, cnt

    # ── BASELINE ────────────────────────────────────────────────────────
    print("\nBASELINE -- no calibration ...")
    t_start = time.time()
    base_preds, base_boxes = run_eval(full_iids)
    base_mAP = compute_mAP(gt, base_preds, full_iids)
    print(f"  mAP@0.5 = {base_mAP:.6f}  boxes = {base_boxes}  ({time.time()-t_start:.1f}s)")

    # ── STRATEGY A: Global power-law scaling ────────────────────────────
    print(f"\nA. Power-law -- s'=clip(s,{EPS},1)^exp  ({len(A_CANDIDATES)} candidates) ...")
    t_start = time.time()
    best_a_exp = 1.0; best_a_mAP = None

    for exp_val in A_CANDIDATES:
        fn = lambda scores, e=exp_val: np.power(np.clip(scores, EPS, 1.0), e)
        pa, _ = run_eval(val_iids, fn)
        ap = compute_mAP(gt, pa, val_iids)
        if best_a_mAP is None or ap > best_a_mAP:
            best_a_mAP = ap; best_a_exp = exp_val

    pa_full, _ = run_eval(full_iids, lambda scores, e=best_a_exp: np.power(np.clip(scores, EPS, 1.0), e))
    map_a = compute_mAP(gt, pa_full, full_iids)
    delta_a = map_a - base_mAP
    print(f"  Best exp={best_a_exp:.3f}  mAP@0.5={map_a:.6f}  (Delta={delta_a:+.6f})  ({time.time()-t_start:.1f}s)")

    # ── STRATEGY B: Global Platt sigmoid recalibration ──────────────────
    print(f"\nB. Platt sigmoid -- s'=sigmoid(S*logit(s)+T)  ({len(B_PARAMS)} combos) ...")
    t_start = time.time()
    best_b_params = {"S": 10.0, "T": 0.0}; best_b_mAP = None

    for S, T in B_PARAMS:
        fn = lambda scores, ss=S, tt=T: expit(ss * np.log(np.clip(scores,EPS,1-EPS)/np.clip(1-scores,EPS,1)) + tt)
        pb, _ = run_eval(val_iids, fn)
        mp = compute_mAP(gt, pb, val_iids)
        if best_b_mAP is None or mp > best_b_mAP:
            best_b_mAP = mp; best_b_params = {"S": float(S), "T": float(T)}

    sp = best_b_params["S"]; tp = best_b_params["T"]
    pb_full, _ = run_eval(full_iids, lambda scores, ss=sp, tt=tp: expit(ss*np.log(np.clip(scores,EPS,1-EPS)/np.clip(1-scores,EPS,1))+tt))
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

    # Coord-descent refinement: tweak per-class after global fit
    cur_class_scale = {c: best_c_scale for c in range(N_CLASSES)}
    for itr in range(2):
        changed = False
        for cid in range(N_CLASSES):
            old = cur_class_scale[cid]; best_sc = old; best_ap = None
            for pct_off in [-50, -40, -30, -20, -10, 0, 10, 20, 30, 40, 50]:
                cand = max(0.1, old * (1.0 + pct_off/100.0))
                fn_local = lambda scores, cv=cand: np.clip(scores * cv, 0.0, 1.0)
                pr, _ = run_eval(val_iids, fn_local)
                ap_loc = compute_mAP(gt, pr, val_iids)
                if best_ap is None or ap_loc > best_ap:
                    best_ap = ap_loc; best_sc = cand
            cur_class_scale[cid] = best_sc
            if abs(best_sc - old) > 1e-4:
                changed = True
        if not changed:
            break

    def mult_cal_final(scores, cid_):
        return np.clip(scores * float(cur_class_scale.get(int(cid_), best_c_scale)), 0.0, 1.0)

    pf, _ = run_eval(full_iids, mult_cal_final)
    map_c = compute_mAP(gt, pf, full_iids)
    delta_c = map_c - base_mAP
    print(f"  mAP@0.5={map_c:.6f}  (Delta={delta_c:+.6f})  ({time.time()-t_start:.1f}s)")

    # ── SUMMARY ─────────────────────────────────────────────────────────
    print("\n" + "="*70)
    print("RESULTS SUMMARY")
    print("="*70)
    deltas = {"A": delta_a, "B": delta_b, "C": delta_c}
    maps_v = {"A": map_a, "B": map_b, "C": map_c}
    labels = {"A": "Power-law", "B": "Platt sigmoid", "C": "Greedy mult."}
    for k in ["A","B","C"]:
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
            "approach": "global_grid_search + coord_descent_refinement",
        },
        "baseline": {"mAP": round(base_mAP, 6), "boxes": base_boxes},
        "strategy_A_power": {
            "mAP": round(map_a, 6), "delta_vs_baseline": round(delta_a, 6),
            "best_parameter": round(float(best_a_exp), 3), "method": "global_grid_search_on_val",
        },
        "strategy_B_platt": {
            "mAP": round(map_b, 6), "delta_vs_baseline": round(delta_b, 6),
            "best_parameters": best_b_params, "method": "global_grid_search_on_val",
        },
        "strategy_C_greedy": {
            "mAP": round(map_c, 6), "delta_vs_baseline": round(delta_c, 6),
            "global_best_scale": round(float(best_c_scale), 3),
            "per_class_scales": {str(k): round(v, 3) for k, v in cur_class_scale.items()},
            "method": "global_grid_search + per_class_coord_descent_on_val",
        },
        "recommendation": {
            "best_strategy": best_k, "delta": round(float(best_d), 6),
            "action": rec_action.get(best_k, ""),
        },
    }
    with open(OUT_DIR / "calibration_results.json", "w") as fh:
        json.dump(cal_results, fh, indent=2)
    print(f"\nSaved: {OUT_DIR}/calibration_results.json")

    rec_scales = {
        "note": "Global params optimized on val fold, applied to full dataset.",
        "strategy_A_power_exponent": round(float(best_a_exp), 3),
        "strategy_B_platt_params": best_b_params,
        "strategy_C_greedy_global_scale": round(float(best_c_scale), 3),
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
        md += "F1-optimal thresholds (R2 Plan A) failed because F1 != AP.\n"
        md += "Pure ranking-based calibration also shows negligible benefit, suggesting model outputs already have\n"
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
