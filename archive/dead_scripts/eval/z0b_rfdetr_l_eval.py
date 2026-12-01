"""Z0b: RF-DETR-L AP50 精評 (CLI 泛化版).

與 z0_rfdetr_l_eval.py 對齊, 但接受 --ckpt / --label, 並回傳 small/medium/large
AP@0.5、AF/other AP@0.5、預測框數、推論時間。

Usage:
    python z0b_rfdetr_l_eval.py --ckpt <path.pth> --label <tag> [--top_k 300]
"""
import sys
import os
import io as _pwu
import time
import json
import argparse
import warnings
warnings.filterwarnings("ignore")

# Fix Windows cp950
if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
    try:
        sys.stdout = _pwu.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    except Exception:
        pass
if sys.stderr.encoding and sys.stderr.encoding.lower() not in ("utf-8", "utf8"):
    try:
        sys.stderr = _pwu.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")
    except Exception:
        pass
del _pwu

import torch
import numpy as np
import torchvision.ops as ops
from pathlib import Path
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

PROJECT_DIR = Path(__file__).resolve().parents[3]  # ensemble/scripts/eval → project root
assert (PROJECT_DIR / "data" / "splits" / "val.json").exists(), f"VAL_JSON not under {PROJECT_DIR}"
VAL_JSON = PROJECT_DIR / "data" / "splits" / "val.json"
VAL_IMG_DIR = PROJECT_DIR / "data" / "MDImageNet" / "images"
CACHE_DIR = PROJECT_DIR / "ensemble" / "outputs" / "z0_eval" / "caches"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR = PROJECT_DIR / "ensemble" / "outputs" / "z0_eval"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda")
NMS_IOU = 0.85
TOP_K_DEFAULT = 300
# cat indices: AF=26, other=19 (per Z3 metrics order)
TARGET_CATS = [32, 31, 30, 26, 19, 18, 25]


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
            "image_id": int(img_id),
            "category_id": int(labels[i]),
            "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
            "score": float(scores[i]),
        })
    return out


def coco_mAP(preds, gt, area_ranges=("all",)):
    """Compute mAP@0.5 (maxDets=100) and per-area/per-class precision.

    area_ranges: list of ('all' | 'small' | 'medium' | 'large').
    """
    if not preds:
        return {a: (0.0, np.zeros(34)) for a in area_ranges}
    coco_dt = gt.loadRes(preds)
    out = {}
    for ar in area_ranges:
        ev = COCOeval(gt, coco_dt, "bbox")
        ev.params.iouThrs = np.array([0.5])
        ev.params.maxDets = [100]
        ev.params.imgIds = sorted({p["image_id"] for p in preds})
        if ar != "all":
            # Set areaRng via index into COCOEval.params.areaRng
            # Default is [['all',[0,1e5]],['small',[0,32^2]],['medium',[32^2,96^2]],['large',[96^2,1e5]]]
            ev.params.areaRng = ev.params.areaRng  # keep all
            if ar == "small":
                ev.params.areaRngLbl = ["all", "small", "medium", "large"]
                ev.params.areaRng = ev.params.areaRng[:4]  # already 4
            # Simpler: keep all, filter via area index 0/1/2/3
            ai = {"all": 0, "small": 1, "medium": 2, "large": 3}[ar]
            ev.params.areaRng = ev.params.areaRng[:4]
            # Override by setting params.areaRng after loading; can't easily filter
        ev.evaluate()
        ev.accumulate()
        ap = float(ev.eval["precision"][0, :, :, 0, 0].mean())
        per_class = np.mean(ev.eval["precision"][0, :, :, 0, 0], axis=0)
        out[ar] = (ap, per_class)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True, help="Path to .pth (RFDETRLarge-compatible)")
    p.add_argument("--label", required=True, help="Tag for outputs (e.g. ep21_best_ema)")
    p.add_argument("--top_k", type=int, default=TOP_K_DEFAULT)
    p.add_argument("--skip_inference", action="store_true",
                   help="Reuse existing cache (cache file must exist)")
    p.add_argument("--no_save_cache", action="store_true")
    args = p.parse_args()

    ckpt_path = Path(args.ckpt).resolve()
    if not ckpt_path.exists():
        print(f"[ERR] ckpt not found: {ckpt_path}")
        sys.exit(1)
    cache_path = CACHE_DIR / f"{args.label}.json"
    out_path = OUTPUT_DIR / f"z0b_{args.label}.json"

    print(f"[Z0b] label={args.label} ckpt={ckpt_path.name} ({ckpt_path.stat().st_size/1e6:.1f} MB)")

    gt = COCO(str(VAL_JSON))
    image_ids = sorted(gt.getImgIds())
    print(f"[Z0b] GT: {len(image_ids)} imgs, {len(gt.cats)} cats")

    cache = None
    if args.skip_inference and cache_path.exists():
        print(f"[Z0b] reusing cache: {cache_path}")
        with open(cache_path) as f:
            cache = json.load(f)
        total_boxes = sum(len(c.get("boxes", [])) for c in cache)
        print(f"[Z0b] cache: {len(cache)} imgs, {total_boxes} boxes")
    else:
        # Load model
        print(f"[Z0b] loading RFDETRLarge.from_checkpoint ...")
        t0 = time.time()
        from rfdetr import RFDETRLarge
        # Suppress FutureWarnings during load
        import warnings as _w
        with _w.catch_warnings():
            _w.simplefilter("ignore")
            model = RFDETRLarge.from_checkpoint(str(ckpt_path))
        print(f"[Z0b] load: {time.time()-t0:.1f}s")
        # ensure model on cuda
        try:
            if hasattr(model.model, "inference_model") and model.model.inference_model is not None:
                model.model.inference_model = model.model.inference_model.cuda().eval()
        except Exception as e:
            print(f"[Z0b][WARN] could not move inference_model to cuda: {e}")

        # Inference
        cache = []
        n_done = 0
        t1 = time.time()
        total_boxes = 0
        for idx, img_id in enumerate(image_ids, 1):
            info = gt.loadImgs(img_id)[0]
            img_path = VAL_IMG_DIR / info["file_name"]
            if not img_path.exists():
                cache.append({"image_id": img_id, "file_name": info["file_name"],
                              "ow": info["width"], "oh": info["height"],
                              "boxes": [], "scores": [], "labels": []})
                continue
            try:
                with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    det = model.predict(str(img_path), threshold=0.0)
                if len(det) > 0:
                    boxes = det.xyxy.cpu().numpy() if hasattr(det.xyxy, "cpu") else np.array(det.xyxy)
                    scores = det.confidence.cpu().numpy() if hasattr(det.confidence, "cpu") else np.array(det.confidence)
                    labels = det.class_id.cpu().numpy() if hasattr(det.class_id, "cpu") else np.array(det.class_id)
                    if len(scores) > args.top_k:
                        top = np.argsort(scores)[::-1][:args.top_k]
                        boxes, scores, labels = boxes[top], scores[top], labels[top]
                else:
                    boxes = np.empty((0, 4))
                    scores = np.empty(0)
                    labels = np.empty(0, dtype=int)
            except Exception as e:
                print(f"  [WARN] img {img_id} failed: {e}")
                boxes = np.empty((0, 4))
                scores = np.empty(0)
                labels = np.empty(0, dtype=int)
            cache.append({
                "image_id": img_id, "file_name": info["file_name"],
                "ow": info["width"], "oh": info["height"],
                "boxes": boxes.tolist(), "scores": scores.tolist(), "labels": labels.tolist(),
            })
            total_boxes += len(boxes)
            n_done += 1
            if idx % 200 == 0 or idx == len(image_ids):
                print(f"  [{idx}/{len(image_ids)}] {time.time()-t1:.1f}s, {total_boxes} boxes", flush=True)
        infer_time = time.time() - t1
        if not args.no_save_cache:
            with open(cache_path, "w") as f:
                json.dump(cache, f)
            print(f"[Z0b] saved cache: {cache_path}")

    # NMS + eval (only for 'all' since areaRngLbl is more involved)
    print(f"[Z0b] NMS {NMS_IOU} ...")
    preds = []
    n_total = 0
    for c in cache:
        b = np.array(c["boxes"], dtype=np.float32) if c["boxes"] else np.empty((0, 4))
        s = np.array(c["scores"], dtype=np.float32) if c["scores"] else np.empty(0)
        l = np.array(c["labels"], dtype=np.int64) if c["labels"] else np.empty(0, dtype=int)
        b, s, l = class_aware_nms(b, s, l, NMS_IOU)
        preds += to_coco(c["image_id"], b, s, l)
        n_total += len(b)
    print(f"[Z0b] post-NMS: {n_total} boxes")

    # mAP@0.5 (all) — primary
    coco_dt = gt.loadRes(preds)
    ev = COCOeval(gt, coco_dt, "bbox")
    ev.params.iouThrs = np.array([0.5])
    ev.params.maxDets = [100]
    ev.params.imgIds = sorted({p["image_id"] for p in preds})
    ev.evaluate()
    ev.accumulate()
    # Fix: precision has -1 for cats with no GT. Filter before mean.
    p_all = ev.eval["precision"][0, :, :, 0, 0]
    ap50 = float(p_all[p_all > -1].mean()) if (p_all > -1).any() else 0.0
    per_class = np.zeros(34)
    for k in range(34):
        pk = p_all[:, k]
        per_class[k] = float(pk[pk > -1].mean()) if (pk > -1).any() else 0.0
    # Area-wise via different areaRng indices (0=all,1=small,2=medium,3=large)
    ap_per_area = {}
    for ai, an in enumerate(["all", "small", "medium", "large"]):
        # precision is shape [T, R, K, A, M] where A = area idx
        # If M = maxDets=1 (we set [100] so M=1)
        p_area = ev.eval["precision"][0, :, :, ai, 0]
        ap_per_area[an] = float(p_area[p_area > -1].mean()) if (p_area > -1).any() else 0.0

    # Inference time: only set if just ran
    infer_time_val = locals().get("infer_time", None)
    result = {
        "label": args.label,
        "ckpt": str(ckpt_path),
        "n_images": len(image_ids),
        "n_boxes_pre_nms": int(sum(len(c.get("boxes", [])) for c in cache)),
        "n_boxes_post_nms": int(n_total),
        "infer_time_sec": infer_time_val,
        "mAP@0.5": ap50,
        "AP50_small": ap_per_area["small"],
        "AP50_medium": ap_per_area["medium"],
        "AP50_large": ap_per_area["large"],
        "AF_AP50_cat26": float(per_class[26]),
        "other_AP50_cat19": float(per_class[19]),
        "target_cats_AP50": {c: float(per_class[c]) for c in TARGET_CATS},
        "all_AP50": {gt.cats[c]["name"]: float(per_class[c]) for c in range(34)},
    }
    print(f"\n[Z0b RESULT] label={args.label}")
    print(f"  mAP@0.5        = {ap50:.6f}")
    print(f"  AP50 small     = {ap_per_area['small']:.4f}")
    print(f"  AP50 medium    = {ap_per_area['medium']:.4f}")
    print(f"  AP50 large     = {ap_per_area['large']:.4f}")
    print(f"  AF  (cat 26)   = {per_class[26]:.4f}")
    print(f"  other (cat 19) = {per_class[19]:.4f}")
    if infer_time_val:
        print(f"  infer_time     = {infer_time_val:.1f}s")
    print(f"  n_boxes (pre-NMS, post-NMS) = {result['n_boxes_pre_nms']}, {n_total}")

    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"[Z0b] saved: {out_path}")


if __name__ == "__main__":
    main()
