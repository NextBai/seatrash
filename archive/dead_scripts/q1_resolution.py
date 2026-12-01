"""Q1: P2 作廢重掃 - 用 ep21 best_ema.pth 重做解析度掃描 (704 錨點先過)."""
import sys
import os
import io as _pwu
import json
import time
import warnings
import hashlib
warnings.filterwarnings("ignore", message=r".*patch size 16.*")
warnings.filterwarnings("ignore", message=r".*positional encoding.*")
warnings.filterwarnings("ignore")
sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)
if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
    try:
        sys.stdout = _pwu.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace", line_buffering=True)
    except Exception:
        pass
del _pwu

import numpy as np
import torch
from pathlib import Path
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

PROJECT_DIR = Path(__file__).resolve().parents[2]
VAL_DIR = PROJECT_DIR / "data" / "splits" / "images" / "val"
VAL_JSON = PROJECT_DIR / "data" / "splits" / "val.json"
OUT_DIR = PROJECT_DIR / "ensemble" / "outputs" / "q1_resolution"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Use ep21 best_ema.pth (per user spec - NOT H4 best_total)
EP21_BEST_EMA = PROJECT_DIR / "assets" / "weights" / "rfdetr_l" / "checkpoints" / "checkpoint_best_ema.pth"

# Z1 evidence recorded SHA (for comparison)
Z1_SHA_RECORDED = "8c84ee7c79183a20eef27ff0c059e4c1cf041b248060d5e748061fb6bf1accdf"
Z1_SIZE_RECORDED = 131.4 * 1024 * 1024  # bytes

# User spec anchor
ANCHOR_TARGET = 0.6929
ANCHOR_TOL = 0.003
RESOLUTIONS = [704, 896, 1120]


def compute_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def print_checkpoint_info(path):
    sha = compute_sha256(path)
    size = os.path.getsize(path)
    mtime = os.path.getmtime(path)
    import datetime
    mtime_str = datetime.datetime.fromtimestamp(mtime).strftime("%Y-%m-%d %H:%M:%S")
    print(f"  [CKPT-INFO] path: {path}", flush=True)
    print(f"  [CKPT-INFO] size: {size:,} bytes ({size/1024/1024:.1f} MB)", flush=True)
    print(f"  [CKPT-INFO] SHA256: {sha}", flush=True)
    print(f"  [CKPT-INFO] SHA first 8: {sha[:8]}", flush=True)
    print(f"  [CKPT-INFO] mtime: {mtime_str}", flush=True)
    # Compare to Z1 evidence
    matches = sha == Z1_SHA_RECORDED
    print(f"  [CKPT-INFO] Z1 SHA match: {matches}", flush=True)
    if not matches:
        print(f"  [CKPT-INFO] Z1 SHA was: {Z1_SHA_RECORDED[:8]}...", flush=True)
    size_match = abs(size - Z1_SIZE_RECORDED) < 1024 * 1024
    print(f"  [CKPT-INFO] Z1 size match (~131.4MB): {size_match}", flush=True)
    return sha, size, mtime


def eval_resolution(res, model, iids, info_by_id, coco_gt, image_ids):
    print(f"\n[Q1.{res}] Setting resolution = {res} ...", flush=True)
    try:
        model.model_config.resolution = res
        if hasattr(model.model, 'inference_model') and model.model.inference_model is not None:
            if hasattr(model.model.inference_model, 'resolution'):
                model.model.inference_model.resolution = res
        eff_res = getattr(model.model_config, 'resolution', '?')
        print(f"  effective resolution: {eff_res}", flush=True)
    except Exception as e:
        print(f"  [WARN] resolution override failed: {e}", flush=True)
        return None, None, 0.0
    coco_results = []
    t0 = time.time()
    for iid in image_ids:
        img_info = info_by_id[iid]
        img_path = VAL_DIR / img_info["file_name"]
        if not img_path.exists():
            continue
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            det = model.predict(str(img_path), threshold=0.001)
        if len(det) > 0:
            boxes = det.xyxy.cpu().numpy() if hasattr(det.xyxy, "cpu") else np.array(det.xyxy)
            scores = det.confidence.cpu().numpy() if hasattr(det.confidence, "cpu") else np.array(det.confidence)
            labels = det.class_id.cpu().numpy() if hasattr(det.class_id, "cpu") else np.array(det.class_id)
        else:
            boxes = np.empty((0, 4))
            scores = np.empty(0)
            labels = np.empty(0, dtype=np.int64)
        ow, oh = img_info["width"], img_info["height"]
        if len(labels) > 0:
            valid = labels < 34
            boxes, scores, labels = boxes[valid], scores[valid], labels[valid]
        for box, score, label in zip(boxes, scores, labels):
            x1, y1, x2, y2 = box
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(ow, x2), min(oh, y2)
            w, h = max(0, x2 - x1), max(0, y2 - y1)
            if w <= 0 or h <= 0:
                continue
            coco_results.append({
                "image_id": int(iid),
                "category_id": int(label),
                "bbox": [float(x1), float(y1), float(w), float(h)],
                "score": float(score),
            })
    elapsed = time.time() - t0
    print(f"  inference: {len(coco_results)} preds, {elapsed:.1f}s", flush=True)
    coco_dt = coco_gt.loadRes(coco_results)
    coco_eval = COCOeval(coco_gt, coco_dt, "bbox")
    coco_eval.params.imgIds = image_ids
    coco_eval.params.iouThrs = np.array([0.5])
    coco_eval.params.maxDets = [100]
    coco_eval.evaluate()
    coco_eval.accumulate()
    precision = coco_eval.eval["precision"][0, :, :, 0, 0]
    per_class_ap = np.mean(precision, axis=0)
    mAP_50 = float(np.mean(per_class_ap))
    return mAP_50, per_class_ap, elapsed


def main():
    print("=" * 80, flush=True)
    print("Q1: P2 作廢重掃 - ep21 best_ema.pth 解析度掃描", flush=True)
    print("  Step 1: 印 ckpt path + epoch + SHA, 對比 Z1 定檔記錄", flush=True)
    print("  Step 2: 704 錨點 — 必須重現 harness 0.6929 ± 0.003", flush=True)
    print("  Step 3: 錨通過才掃 896/1120", flush=True)
    print("=" * 80, flush=True)

    # Step 1: Checkpoint info
    print("\n[Q1.1] Checkpoint info:", flush=True)
    if not EP21_BEST_EMA.exists():
        print(f"  [FAIL] {EP21_BEST_EMA} not found")
        return 1
    sha, size, mtime = print_checkpoint_info(EP21_BEST_EMA)

    # Step 2: 704 anchor
    from rfdetr import RFDETRLarge
    import warnings as _w
    print(f"\n[Q1.2] Loading RF-DETR-L from {EP21_BEST_EMA.name} ...", flush=True)
    with _w.catch_warnings():
        _w.simplefilter("ignore")
        model = RFDETRLarge.from_checkpoint(str(EP21_BEST_EMA))
    print(f"  loaded.", flush=True)

    coco_gt = COCO(str(VAL_JSON))
    image_ids = sorted(coco_gt.getImgIds())
    info_by_id = {img['id']: img for img in coco_gt.dataset['images']}
    print(f"  val: {len(image_ids)} imgs", flush=True)

    # 704 anchor first
    print(f"\n[Q1.3] 704 錨點 (must reproduce {ANCHOR_TARGET} ± {ANCHOR_TOL}) ...", flush=True)
    mAP_704, per_class_704, t_704 = eval_resolution(704, model, image_ids, info_by_id, coco_gt, image_ids)
    delta_704 = mAP_704 - ANCHOR_TARGET
    anchor_pass = abs(delta_704) <= ANCHOR_TOL
    print(f"  [Q1.704] mAP@0.5 = {mAP_704:.4f}  Δ vs anchor: {delta_704:+.4f}  anchor_pass: {anchor_pass}", flush=True)

    if not anchor_pass:
        print(f"\n[Q1] [FAIL] 704 錨點未通過,禁止繼續掃", flush=True)
        # Save partial result
        report = {
            "checkpoint": str(EP21_BEST_EMA),
            "checkpoint_sha": sha,
            "checkpoint_sha_first8": sha[:8],
            "z1_sha_recorded": Z1_SHA_RECORDED,
            "z1_sha_match": sha == Z1_SHA_RECORDED,
            "z1_size_recorded_mb": 131.4,
            "actual_size_mb": round(size / 1024 / 1024, 1),
            "anchor_704_mAP_50": mAP_704,
            "anchor_target": ANCHOR_TARGET,
            "anchor_tol": ANCHOR_TOL,
            "anchor_pass": False,
            "delta_vs_anchor": delta_704,
            "scan_aborted_at_704": True,
        }
        with open(OUT_DIR / "q1_report.json", "w") as f:
            json.dump(report, f, indent=2)
        print(f"  [Q1] Report: {OUT_DIR / 'q1_report.json'}", flush=True)
        return 1

    # 704 pass, scan 896/1120
    results = {
        "704": {"mAP_50": mAP_704, "per_class_ap": {cid: float(per_class_704[cid]) for cid in range(34)}, "inference_time_s": t_704},
    }
    for res in [896, 1120]:
        mAP, per_class, t = eval_resolution(res, model, image_ids, info_by_id, coco_gt, image_ids)
        results[str(res)] = {
            "mAP_50": mAP,
            "per_class_ap": {cid: float(per_class[cid]) for cid in range(34)},
            "inference_time_s": t,
        }
        print(f"  [Q1.{res}] mAP@0.5 = {mAP:.4f}  Δ vs 704: {mAP-mAP_704:+.4f}  Δ vs anchor: {mAP-ANCHOR_TARGET:+.4f}", flush=True)

    # Summary
    print(f"\n=== Q1 Summary Table ===", flush=True)
    print(f"{'Resolution':<12s} {'mAP@0.5':<10s} {'Δ vs 704':<12s} {'Δ vs anchor':<14s} {'time(s)':<10s}", flush=True)
    print(f"{'-'*12:<12s} {'-'*10:<10s} {'-'*12:<12s} {'-'*14:<14s} {'-'*10:<10s}", flush=True)
    print(f"{'704':<12d} {mAP_704:<10.4f} {0.0:<+12.4f} {mAP_704-ANCHOR_TARGET:<+14.4f} {t_704:<10.1f}", flush=True)
    for res in [896, 1120]:
        r = results[str(res)]
        mAP = r["mAP_50"]
        t = r["inference_time_s"]
        print(f"{res:<12d} {mAP:<10.4f} {mAP-mAP_704:<+12.4f} {mAP-ANCHOR_TARGET:<+14.4f} {t:<10.1f}", flush=True)

    report = {
        "checkpoint": str(EP21_BEST_EMA),
        "checkpoint_sha": sha,
        "checkpoint_sha_first8": sha[:8],
        "z1_sha_recorded": Z1_SHA_RECORDED,
        "z1_sha_match": sha == Z1_SHA_RECORDED,
        "z1_size_recorded_mb": 131.4,
        "actual_size_mb": round(size / 1024 / 1024, 1),
        "anchor_target": ANCHOR_TARGET,
        "anchor_tol": ANCHOR_TOL,
        "anchor_704_mAP_50": mAP_704,
        "anchor_704_pass": True,
        "results": results,
    }
    with open(OUT_DIR / "q1_report.json", "w") as f:
        json.dump(report, f, indent=2)
    print(f"\n[Q1] Report: {OUT_DIR / 'q1_report.json'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
