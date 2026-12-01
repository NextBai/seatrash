#!/usr/bin/env python3
"""Night push P1-P4: CPU WBF/calibration sweep on val caches.

Baseline: 3-src WBF 2:2:1 iou=0.85 conf=avg skip=0.001 maxDets=100
Metric: scripts.eval_map50.macro_mAP50 (34-class macro, IoU=0.5)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torchvision.ops as tvops
from ensemble_boxes import weighted_boxes_fusion
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

PROJECT = Path(__file__).resolve().parents[3]

CACHE_DIR = PROJECT / "ensemble" / "outputs" / "cache"
VAL_JSON = PROJECT / "data" / "splits" / "val.json"
OUT_DIR = PROJECT / "ensemble" / "outputs" / "night_push"
OUT_DIR.mkdir(parents=True, exist_ok=True)

NMS_IOU = 0.85
WBF_IOU = 0.85
WBF_WEIGHTS = (2.0, 2.0, 1.0)
CONF_TYPE = "avg"
MAX_DETS = 100
SEED = 42

# Residual / weak classes from PHASE4 + ECDet per-class
AF, OTHER = 26, 19
WEAK = {19, 26, 31, 32, 30, 17}  # other, AF, non_food_plastic_container, aluminum, non_pet_food, syringe


def class_aware_nms(boxes, scores, labels, iou_thr):
    if len(boxes) == 0:
        return boxes, scores, labels
    keep = tvops.batched_nms(
        torch.from_numpy(boxes).float(),
        torch.from_numpy(scores).float(),
        torch.from_numpy(labels).long(),
        iou_thr,
    )
    return boxes[keep], scores[keep], labels[keep]


def load_cache(name: str):
    with open(CACHE_DIR / name, encoding="utf-8") as f:
        raw = json.load(f)
    out = []
    for c in raw:
        b = np.array(c["boxes"], dtype=np.float32) if c["boxes"] else np.empty((0, 4), np.float32)
        s = np.array(c["scores"], dtype=np.float32) if c["scores"] else np.empty(0, np.float32)
        l = np.array(c["labels"], dtype=np.int64) if c["labels"] else np.empty(0, np.int64)
        if len(l):
            ok = (l >= 0) & (l < 34)
            b, s, l = b[ok], s[ok], l[ok]
        b, s, l = class_aware_nms(b, s, l, NMS_IOU)
        out.append(
            {
                "image_id": int(c["image_id"]),
                "file_name": c.get("file_name"),
                "ow": int(c["ow"]),
                "oh": int(c["oh"]),
                "boxes": b,
                "scores": s,
                "labels": l,
            }
        )
    return out


def wbf_one(sources, ow, oh, skip, class_scale: dict | None):
    """sources: list of (boxes xyxy, scores, labels, weight)."""
    fused_b, fused_s, fused_l = [], [], []
    classes = set()
    for b, _, l, _ in sources:
        if len(l):
            classes.update(np.unique(l).tolist())
    for cls_id in sorted(classes):
        bl, sl, wl = [], [], []
        for boxes, scores, labels, w in sources:
            if len(labels) == 0:
                continue
            m = labels == cls_id
            ba = boxes[m].astype(np.float32)
            sa = scores[m].astype(np.float32)
            if class_scale and cls_id in class_scale:
                sa = np.clip(sa * class_scale[cls_id], 0.0, 1.0)
            if len(ba):
                areas = (ba[:, 2] - ba[:, 0]) * (ba[:, 3] - ba[:, 1])
                ok = areas > 1e-6
                ba, sa = ba[ok], sa[ok]
            if len(ba):
                bn = ba.copy()
                bn[:, [0, 2]] /= ow
                bn[:, [1, 3]] /= oh
                bn = np.clip(bn, 0.0, 1.0)
                bl.append(bn.tolist())
                sl.append(sa.tolist())
                wl.append(w)
        if not bl:
            continue
        fb, fs, _ = weighted_boxes_fusion(
            bl,
            sl,
            labels_list=[np.zeros(len(x), dtype=int).tolist() for x in bl],
            weights=wl,
            iou_thr=WBF_IOU,
            skip_box_thr=skip,
            conf_type=CONF_TYPE,
        )
        if len(fb) == 0:
            continue
        fb = np.array(fb, dtype=np.float32)
        fb[:, [0, 2]] *= ow
        fb[:, [1, 3]] *= oh
        fused_b.append(fb)
        fused_s.append(np.array(fs, dtype=np.float32))
        fused_l.append(np.full(len(fb), cls_id, dtype=np.int64))
    if not fused_b:
        return np.empty((0, 4), np.float32), np.empty(0, np.float32), np.empty(0, np.int64)
    return np.vstack(fused_b), np.concatenate(fused_s), np.concatenate(fused_l)


def to_coco(iid, boxes, scores, labels, as_int=False):
    out = []
    for box, sc, lab in zip(boxes, scores, labels):
        x1, y1, x2, y2 = [float(v) for v in box]
        x1, y1 = max(0.0, x1), max(0.0, y1)
        w, h = max(0.0, x2 - x1), max(0.0, y2 - y1)
        if w <= 0 or h <= 0:
            continue
        if as_int:
            x1, y1, w, h = int(round(x1)), int(round(y1)), int(round(w)), int(round(h))
            if w <= 0 or h <= 0:
                continue
        out.append(
            {
                "image_id": int(iid),
                "category_id": int(lab),
                "bbox": [x1, y1, w, h],
                "score": float(sc),
            }
        )
    return out


def fuse_all(d, e, r, skip, class_scale, as_int, max_dets):
    preds = []
    n_box = 0
    for a, b, c in zip(d, e, r):
        assert a["image_id"] == b["image_id"] == c["image_id"]
        ow, oh = a["ow"], a["oh"]
        src = [
            (a["boxes"], a["scores"], a["labels"], WBF_WEIGHTS[0]),
            (b["boxes"], b["scores"], b["labels"], WBF_WEIGHTS[1]),
            (c["boxes"], c["scores"], c["labels"], WBF_WEIGHTS[2]),
        ]
        fb, fs, fl = wbf_one(src, ow, oh, skip, class_scale)
        if len(fb) > max_dets:
            top = np.argsort(-fs)[:max_dets]
            fb, fs, fl = fb[top], fs[top], fl[top]
        rows = to_coco(a["image_id"], fb, fs, fl, as_int=as_int)
        n_box += len(rows)
        preds.extend(rows)
    return preds, n_box


_GT = None


def eval_preds(preds):
    """F3/H1 harness: precision[0,:,:,0,0] mean, imgIds restricted, maxDets=100."""
    global _GT
    if _GT is None:
        _GT = COCO(str(VAL_JSON))
    if not preds:
        return 0.0, [None] * 34
    coco_dt = _GT.loadRes(preds)
    ev = COCOeval(_GT, coco_dt, "bbox")
    ev.params.iouThrs = np.array([0.5])
    ev.params.maxDets = [100]
    ev.params.catIds = list(range(34))
    ev.params.imgIds = sorted({p["image_id"] for p in preds})
    ev.evaluate()
    ev.accumulate()
    precision = ev.eval["precision"][0, :, :, 0, 0]  # R x K
    ap = []
    for k in range(precision.shape[1]):
        valid = precision[:, k]
        valid = valid[valid > -1]
        ap.append(float(valid.mean()) if valid.size else None)
    finite = [x for x in ap if x is not None]
    macro = float(np.mean(finite)) if finite else 0.0
    return macro, ap


def main():
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    t0 = time.time()
    print("[night] loading caches...", flush=True)
    d = load_cache("dfine_cache.json")
    e = load_cache("ecdet_cache.json")
    r = load_cache("rfdetr_l_cache.json")
    print(f"[night] {len(d)} imgs  load {time.time()-t0:.1f}s", flush=True)

    # sanity: image_id alignment
    assert [x["image_id"] for x in d] == [x["image_id"] for x in e] == [x["image_id"] for x in r]

    experiments = []

    def run(name, skip=0.001, scale=None, as_int=False, max_dets=MAX_DETS):
        t1 = time.time()
        preds, n_box = fuse_all(d, e, r, skip, scale, as_int, max_dets)
        macro, ap = eval_preds(preds)
        rec = {
            "name": name,
            "skip": skip,
            "as_int": as_int,
            "max_dets": max_dets,
            "scale": scale,
            "n_box": n_box,
            "mAP50": macro,
            "seconds": round(time.time() - t1, 1),
            "ap19": ap[19] if ap[19] is not None else None,
            "ap26": ap[26] if ap[26] is not None else None,
        }
        experiments.append(rec)
        print(
            f"[night] {name:40s} mAP={macro:.4f} boxes={n_box} t={rec['seconds']}s "
            f"other={rec['ap19']} AF={rec['ap26']}",
            flush=True,
        )
        with open(OUT_DIR / "sweep_p1_p4.json", "w", encoding="utf-8") as f:
            json.dump({"experiments": experiments, "elapsed": time.time() - t0}, f, indent=2)
        return rec, preds

    # P0 baseline (reproduce F3-like from cache)
    base, base_preds = run("baseline_skip0.001_float_dets100", skip=0.001, as_int=False)

    # P1 skip_box_thr
    for skip in (0.01, 0.03, 0.05, 0.0):
        run(f"P1_skip{skip}", skip=skip)

    # P3 int coords
    run("P3_int_round", skip=0.001, as_int=True)

    # P4 max dets (eval still maxDets=100 inside COCOeval; extra boxes can still help ranking)
    run("P4_maxdets300_eval100", skip=0.001, max_dets=300)

    # P2 class scales: down-weight residual FP without dropping boxes (scale scores)
    for k, sc in [
        ("P2_af0.7", {AF: 0.7}),
        ("P2_af0.5_other0.7", {AF: 0.5, OTHER: 0.7}),
        ("P2_weak0.6", {c: 0.6 for c in WEAK}),
        ("P2_af1.2", {AF: 1.2}),  # boost recall on AF (may add FP)
        ("P2_other1.2", {OTHER: 1.2}),
    ]:
        run(k, skip=0.001, scale=sc)

    # combo: best skip so far × int
    best_skip = max(
        (x for x in experiments if x["name"].startswith("P1_") or x["name"].startswith("baseline")),
        key=lambda x: x["mAP50"],
    )
    if best_skip["name"] != "baseline_skip0.001_float_dets100":
        run("combo_bestskip_int", skip=best_skip["skip"], as_int=True)

    ranked = sorted(experiments, key=lambda x: x["mAP50"], reverse=True)
    best = ranked[0]
    delta = best["mAP50"] - base["mAP50"]
    board = {
        "baseline_name": base["name"],
        "baseline_mAP50": base["mAP50"],
        "h1_anchor": 0.7659,
        "f3_anchor": 0.7624,
        "best": best,
        "delta_vs_this_baseline": delta,
        "delta_vs_h1": best["mAP50"] - 0.7659,
        "pass_threshold_0.003": delta >= 0.003,
        "ranked": ranked,
        "elapsed_s": time.time() - t0,
    }
    with open(OUT_DIR / "leaderboard.json", "w", encoding="utf-8") as f:
        json.dump(board, f, indent=2)
    print(
        f"\n[night] BEST {best['name']} mAP={best['mAP50']:.4f} "
        f"Δvs_run={delta:+.4f} Δvs_H1={best['mAP50']-0.7659:+.4f}",
        flush=True,
    )
    print(f"[night] done in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
