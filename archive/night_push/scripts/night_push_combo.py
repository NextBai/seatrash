#!/usr/bin/env python3
"""Night push val combos. Test CSV emit from T2 raw is DISABLED.

Val combos (must beat baseline 0.7642):
  C1 skip0.03 + AF*0.7, dets=100
  C2 AF*0.7, dets=300
  C3 skip0.03 + AF*0.7, dets=300
  C4 dets=200 (between 100 and 300)

Do NOT emit test CSVs from archive T2 raw. T2 dfine_preds.json is a
single-class flood (all label=30) and produced public 0.6049.
Test files must come from F4 LIVE (`infer_submit.py`) or a source that
passes assert_source_not_collapsed / assert_csv_rows_sane.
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
T2_RAW = PROJECT / "archive" / "ensemble_outputs" / "t2_test_inference" / "pseudo_label_raw"
OUT = PROJECT / "ensemble" / "outputs" / "night_push"
OUT.mkdir(parents=True, exist_ok=True)

NMS_IOU = 0.85
WBF_IOU = 0.85
W = (2.0, 2.0, 1.0)
AF, OTHER = 26, 19


def nms(boxes, scores, labels):
    if len(boxes) == 0:
        return boxes, scores, labels
    keep = tvops.batched_nms(
        torch.from_numpy(boxes).float(),
        torch.from_numpy(scores).float(),
        torch.from_numpy(labels).long(),
        NMS_IOU,
    )
    return boxes[keep], scores[keep], labels[keep]


def wbf_one(sources, ow, oh, skip, scale):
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
            if scale and cls_id in scale:
                sa = np.clip(sa * scale[cls_id], 0.0, 1.0)
            if len(ba):
                areas = (ba[:, 2] - ba[:, 0]) * (ba[:, 3] - ba[:, 1])
                ok = areas > 1e-6
                ba, sa = ba[ok], sa[ok]
            if len(ba):
                bn = ba.copy()
                bn[:, [0, 2]] /= max(ow, 1)
                bn[:, [1, 3]] /= max(oh, 1)
                bn = np.clip(bn, 0.0, 1.0)
                bl.append(bn.tolist())
                sl.append(sa.tolist())
                wl.append(w)
        if not bl:
            continue
        fb, fs, _ = weighted_boxes_fusion(
            bl, sl,
            labels_list=[np.zeros(len(x), dtype=int).tolist() for x in bl],
            weights=wl, iou_thr=WBF_IOU, skip_box_thr=skip, conf_type="avg",
        )
        if len(fb) == 0:
            continue
        fb = np.array(fb, np.float32)
        fb[:, [0, 2]] *= ow
        fb[:, [1, 3]] *= oh
        fused_b.append(fb)
        fused_s.append(np.array(fs, np.float32))
        fused_l.append(np.full(len(fb), cls_id, np.int64))
    if not fused_b:
        return np.empty((0, 4), np.float32), np.empty(0, np.float32), np.empty(0, np.int64)
    return np.vstack(fused_b), np.concatenate(fused_s), np.concatenate(fused_l)


def load_val():
    def one(name):
        raw = json.load(open(CACHE_DIR / name, encoding="utf-8"))
        out = []
        for c in raw:
            b = np.array(c["boxes"], np.float32) if c["boxes"] else np.empty((0, 4), np.float32)
            s = np.array(c["scores"], np.float32) if c["scores"] else np.empty(0, np.float32)
            l = np.array(c["labels"], np.int64) if c["labels"] else np.empty(0, np.int64)
            if len(l):
                ok = (l >= 0) & (l < 34)
                b, s, l = b[ok], s[ok], l[ok]
            b, s, l = nms(b, s, l)
            out.append((int(c["image_id"]), int(c["ow"]), int(c["oh"]), b, s, l, c.get("file_name")))
        return out
    d, e, r = one("dfine_cache.json"), one("ecdet_cache.json"), one("rfdetr_l_cache.json")
    assert [x[0] for x in d] == [x[0] for x in e] == [x[0] for x in r]
    return d, e, r


def fuse_val(d, e, r, skip, scale, max_dets, as_int=False):
    preds = []
    n = 0
    for a, b, c in zip(d, e, r):
        iid, ow, oh = a[0], a[1], a[2]
        src = [(a[3], a[4], a[5], W[0]), (b[3], b[4], b[5], W[1]), (c[3], c[4], c[5], W[2])]
        fb, fs, fl = wbf_one(src, ow, oh, skip, scale)
        if len(fb) > max_dets:
            top = np.argsort(-fs)[:max_dets]
            fb, fs, fl = fb[top], fs[top], fl[top]
        for box, sc, lab in zip(fb, fs, fl):
            x1, y1, x2, y2 = map(float, box)
            x1, y1 = max(0.0, x1), max(0.0, y1)
            w, h = max(0.0, x2 - x1), max(0.0, y2 - y1)
            if w <= 0 or h <= 0:
                continue
            if as_int:
                x1, y1, w, h = int(round(x1)), int(round(y1)), int(round(w)), int(round(h))
                if w <= 0 or h <= 0:
                    continue
            preds.append({"image_id": iid, "category_id": int(lab), "bbox": [x1, y1, w, h], "score": float(sc)})
            n += 1
    return preds, n


def eval_map(preds, gt):
    """34-class macro mAP@0.5. Filter precision==-1. maxDets=[100] so M index 0 is 100."""
    if not preds:
        return 0.0
    dt = gt.loadRes(preds)
    ev = COCOeval(gt, dt, "bbox")
    ev.params.iouThrs = np.array([0.5])
    ev.params.maxDets = [100]
    ev.params.catIds = list(range(34))
    ev.params.imgIds = sorted({p["image_id"] for p in preds})
    ev.evaluate(); ev.accumulate()
    prec = ev.eval["precision"][0, :, :, 0, 0]  # R x K
    per = []
    for k in range(prec.shape[1]):
        valid = prec[:, k]
        valid = valid[valid > -1]
        per.append(float(valid.mean()) if valid.size else np.nan)
    return float(np.nanmean(np.asarray(per, dtype=np.float64)))


def _label_stats(labels_iter):
    chunks = []
    for x in labels_iter:
        a = np.asarray(x, dtype=np.int64).ravel()
        if a.size:
            chunks.append(a)
    if not chunks:
        return 0, 0, 0.0, -1
    all_l = np.concatenate(chunks)
    uniq, counts = np.unique(all_l, return_counts=True)
    top_i = int(np.argmax(counts))
    return int(len(all_l)), int(len(uniq)), float(counts[top_i] / len(all_l)), int(uniq[top_i])


def assert_source_not_collapsed(name, items, min_classes=8, max_share=0.50):
    """Refuse a prediction source that is a single-class flood.

    T2 archive dfine_preds.json: 627600 boxes, all label=30.
    """
    n, n_cls, share, top = _label_stats(rec[5] for rec in items)
    if n == 0 or n_cls < min_classes or share > max_share:
        raise RuntimeError(
            f"{name}: collapsed labels n={n} n_cls={n_cls} "
            f"top_share={share:.3f} top={top}. "
            "Refuse T2-raw / single-class flood. Do not emit test CSV."
        )


def assert_csv_rows_sane(rows, n_images, max_per_img=100, min_classes=8, max_share=0.40):
    """Refuse fused test rows that would tank public mAP (per-image maxDets=100).

    Official cap is always 100. Do not pass max_dets through here — C3 at 300
    had 34 classes and top_share≈0.21, so class-mix alone does not catch it.
    """
    if not rows:
        raise RuntimeError("empty CSV rows; refuse emit")
    n, n_cls, share, top = _label_stats([r[1] for r in rows])
    mean_n = n / max(n_images, 1)
    cap = 100
    if mean_n > cap + 1e-6:
        raise RuntimeError(
            f"mean boxes/img={mean_n:.1f} > {cap}; "
            "official eval is per-image maxDets=100. Refuse emit."
        )
    if n_cls < min_classes or share > max_share:
        raise RuntimeError(
            f"fused CSV collapsed n={n} n_cls={n_cls} "
            f"top_share={share:.3f} top={top}. Refuse emit."
        )


def load_t2():
    """Load T2 raw only if every source has a real 34-class distribution.

    The archived T2 dfine_preds.json is poisoned (all class 30) and must fail here.
    """
    def one(name):
        raw = json.load(open(T2_RAW / name, encoding="utf-8"))
        out = []
        for c in raw:
            b = np.array(c["boxes"], np.float32) if c["boxes"] else np.empty((0, 4), np.float32)
            s = np.array(c["scores"], np.float32) if c["scores"] else np.empty(0, np.float32)
            l = np.array(c["labels"], np.int64) if c["labels"] else np.empty(0, np.int64)
            b, s, l = nms(b, s, l)
            out.append((c["image_filename"], int(c["ow"]), int(c["oh"]), b, s, l))
        return out
    d = one("dfine_preds.json")
    e = one("ecdet_preds.json")
    r = one("rfdetr_preds.json")
    assert [x[0] for x in d] == [x[0] for x in e] == [x[0] for x in r]
    assert_source_not_collapsed("T2 dfine_preds.json", d)
    assert_source_not_collapsed("T2 ecdet_preds.json", e)
    assert_source_not_collapsed("T2 rfdetr_preds.json", r)
    return d, e, r


def emit_test(d, e, r, skip, scale, max_dets, as_int, path: Path):
    raise RuntimeError(
        "emit_test is disabled. T2 raw produced public 0.6049. "
        "Test CSV = infer_submit.py / F4 LIVE only. "
        f"(refused path={path} max_dets={max_dets})"
    )


def main():
    t0 = time.time()
    print("[combo] load val caches", flush=True)
    d, e, r = load_val()
    gt = COCO(str(VAL_JSON))
    recs = []

    def run(name, skip, scale, dets, as_int=False):
        t1 = time.time()
        preds, n = fuse_val(d, e, r, skip, scale, dets, as_int)
        m = eval_map(preds, gt)
        rec = {"name": name, "skip": skip, "scale": scale, "max_dets": dets, "as_int": as_int, "n_box": n, "mAP50": m, "t": round(time.time()-t1, 1)}
        recs.append(rec)
        print(f"[combo] {name:32s} mAP={m:.4f} boxes={n} t={rec['t']}s", flush=True)
        json.dump({"recs": recs}, open(OUT / "combo_sweep.json", "w"), indent=2)
        return rec

    run("C0_base_d100", 0.001, None, 100)
    run("C1_skip03_af07_d100", 0.03, {AF: 0.7}, 100)
    run("C2_af07_d300", 0.001, {AF: 0.7}, 300)
    run("C3_skip03_af07_d300", 0.03, {AF: 0.7}, 300)
    run("C4_d200", 0.001, None, 200)
    run("C5_af07_d200", 0.001, {AF: 0.7}, 200)
    run("C6_skip03_d300", 0.03, None, 300)
    run("C7_af05_d300", 0.001, {AF: 0.5, OTHER: 0.7}, 300)
    run("C8_int_d300", 0.001, None, 300, as_int=True)

    best = max(recs, key=lambda x: x["mAP50"])
    print(f"[combo] BEST {best['name']} {best['mAP50']:.4f}", flush=True)

    print(
        "[combo] SKIP test emit from T2 raw "
        "(poisoned: dfine all class 30 → public 0.6049). "
        "Val sweep only. Test CSV = F4 LIVE or infer_submit.py.",
        flush=True,
    )
    emit_info = [{"skipped": True, "reason": "T2 raw single-class flood; refuse emit"}]

    board = json.load(open(OUT / "leaderboard.json", encoding="utf-8")) if (OUT / "leaderboard.json").exists() else {}
    board["combo"] = {"recs": recs, "best": best, "test_csvs": emit_info, "elapsed": time.time() - t0}
    json.dump(board, open(OUT / "leaderboard.json", "w"), indent=2)
    print(f"[combo] done {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
