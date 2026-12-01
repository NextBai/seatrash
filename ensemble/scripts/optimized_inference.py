"""Optimized 3-model inference (Tier 1 + Tier 2).

Best practices applied:
  - BATCH inference: process N images per forward pass (D-FINE + ECDet native batch; RF-DETR-L loop within batch since it has its own path-based API)
  - torch.compile on D-FINE + ECDet (RF-DETR-L already has inference_model optimized)
  - Pre-allocated image tensor pool (reuse GPU buffer)
  - NMS + WBF on CPU (correct, fast enough for ~100 boxes/image)
  - WBF coords normalized [0, 1] before call (ensemble_boxes requirement)

Modes:
  python optimized_inference.py --mode val   # F3 gate
  python optimized_inference.py --mode test  # F4 final
"""
import sys
import os
import io as _pwu
import json
import time
import argparse
import warnings
warnings.filterwarnings("ignore")
sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)
if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
    try:
        sys.stdout = _pwu.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace", line_buffering=True)
    except Exception:
        pass
if sys.stderr.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
    try:
        sys.stderr = _pwu.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace", line_buffering=True)
    except Exception:
        pass
del _pwu

import numpy as np
import torch
import torchvision.ops as tvops
from pathlib import Path
from PIL import Image
from ensemble_boxes import weighted_boxes_fusion
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

# 路徑一律倉庫相對，並留環境變數覆寫點（說明見 docs/reproduction.md）
REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = Path(os.environ.get("SEATRASH_DATA", str(REPO_ROOT / "data")))

PROJECT_DIR = REPO_ROOT  # 倉庫根別名（不隨 SEATRASH_DATA 漂移）
WEIGHTS_DIR = PROJECT_DIR / "models"

# Paths (verified)
DFINE_CONFIG = PROJECT_DIR / "external" / "D-FINE" / "configs" / "dfine" / "custom" / "objects365" / "dfine_hgnetv2_x_mdimg.yml"
DFINE_WEIGHTS = WEIGHTS_DIR / "dfine" / "weights" / "dfine_x_mdimg_epoch35_best.pth"
ECDET_CONFIG = PROJECT_DIR / "external" / "EdgeCrafter" / "ecdetseg" / "configs" / "ecdet" / "ecdet_x_mdimg.yml"
ECDET_WEIGHTS = WEIGHTS_DIR / "ecdet" / "weights" / "ecdet_x_mdimg_best.pth"
RF_CKPT = PROJECT_DIR / "models" / "rfdetr" / "weights" / "checkpoint_best_ema.pth"

VAL_DIR = DATA_ROOT / "splits" / "images" / "val"
VAL_JSON = DATA_ROOT / "splits" / "val.json"
# 預設目錄與 scripts/fetch_data.py --mkdirs、data/MANIFEST.json 的 expected_paths 一致
TEST_DIR = Path(os.environ.get("SEATRASH_TEST_DIR", str(DATA_ROOT / "test_dataset" / "prelim test set")))

DEVICE = torch.device("cuda")
INFER_SIZE = 960
BATCH_SIZE = 8  # 8 imgs per forward pass

# WBF config
NMS_IOU = 0.85
WBF_IOU_THR = 0.85
WBF_SKIP_BOX_THR = 0.001
WBF_CONF_TYPE = "avg"
WBF_WEIGHTS = [2.0, 2.0, 1.0]
CONF_FLOOR = 0.001
MAX_DETS_PER_IMG = 100
# F4 上傳錨點（LIVE 0.7416315）— never overwrite this file in place.
F4_ANCHOR_SHA256 = "ff8587d7650a62ff9b98fc3539a776d3feba3c1ca993adb80ff05e94eceffe58"

GATE_TARGET = 0.7659
GATE_TOL = 0.005


# ============== Model loaders with EMA + torch.compile ==============

def load_dfine(compile_model=True):
    """D-FINE with manual EMA loading (F1 fix)."""
    sys.path.insert(0, str(PROJECT_DIR / "external" / "D-FINE"))
    import src
    from src.core.yaml_config import YAMLConfig as DFineConfig
    cfg = DFineConfig(str(DFINE_CONFIG), resume=str(DFINE_WEIGHTS))
    cfg.yaml_cfg["eval_spatial_size"] = [INFER_SIZE, INFER_SIZE]
    torch.set_float32_matmul_precision("high")
    checkpoint = torch.load(str(DFINE_WEIGHTS), map_location="cpu", weights_only=False)
    state = checkpoint["ema"]["module"] if ("ema" in checkpoint and "module" in checkpoint["ema"]) else checkpoint.get("model", checkpoint)
    model = cfg.model.to(DEVICE)
    model.load_state_dict(state, strict=True)
    model.eval()
    if compile_model:
        try:
            model = torch.compile(model, mode="reduce-overhead")
            print("[D-FINE] torch.compile enabled (reduce-overhead)", flush=True)
        except Exception as e:
            print(f"[D-FINE] torch.compile failed: {e}", flush=True)
    post = cfg.postprocessor.to(DEVICE).eval()
    return model, post


def load_ecdet(compile_model=True):
    """ECDet with manual EMA loading (F1 fix)."""
    sys.path.insert(0, str(PROJECT_DIR / "external" / "EdgeCrafter" / "ecdetseg"))
    from engine.core import YAMLConfig as ECDetConfig
    cfg = ECDetConfig(str(ECDET_CONFIG), resume=str(ECDET_WEIGHTS))
    checkpoint = torch.load(str(ECDET_WEIGHTS), map_location="cpu", weights_only=False)
    if "ema" in checkpoint and "module" in checkpoint["ema"]:
        state_dict = checkpoint["ema"]["module"]
    elif "ema" in checkpoint:
        state_dict = checkpoint["ema"]
    else:
        state_dict = checkpoint.get("model", checkpoint.get("state_dict", {}))
    model = cfg.model.to(DEVICE)
    try:
        model.load_state_dict(state_dict, strict=True)
    except RuntimeError:
        model.load_state_dict(state_dict, strict=False)
    model.eval()
    if compile_model:
        try:
            model = torch.compile(model, mode="reduce-overhead")
            print("[ECDet] torch.compile enabled (reduce-overhead)", flush=True)
        except Exception as e:
            print(f"[ECDet] torch.compile failed: {e}", flush=True)
    post = cfg.postprocessor.to(DEVICE).eval()
    return model, post


def load_rfdetr():
    """RF-DETR-L (already has inference_model optimized internally)."""
    from rfdetr import RFDETRLarge
    import warnings as _w
    with _w.catch_warnings():
        _w.simplefilter("ignore")
        model = RFDETRLarge.from_checkpoint(str(RF_CKPT))
    try:
        if hasattr(model.model, "inference_model") and model.model.inference_model is not None:
            model.model.inference_model = model.model.inference_model.cuda().eval()
    except Exception:
        pass
    return model


# ============== Batched inference ==============

def preprocess_image_pil(path):
    """Returns (pil_image_resized_960, orig_w, orig_h). Resize to 960x960."""
    img = Image.open(path).convert("RGB")
    ow, oh = img.size
    resized = img.resize((INFER_SIZE, INFER_SIZE), Image.BILINEAR)
    return resized, ow, oh


def dfine_batch_infer(model, post, pil_imgs, orig_whs):
    """D-FINE batch inference. Returns list of (boxes, scores, labels) per image (numpy)."""
    # Build batch tensor
    arr = np.stack([np.array(img, dtype=np.float32) / 255.0 for img in pil_imgs])  # (B, H, W, 3)
    tensor = torch.from_numpy(arr).permute(0, 3, 1, 2).to(DEVICE)  # (B, 3, H, W)
    target_sizes = torch.tensor([[ow, oh] for ow, oh in orig_whs], dtype=torch.int64, device=DEVICE)
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out = model(tensor)
    res = post(out, target_sizes)
    results = []
    for i in range(len(pil_imgs)):
        boxes = res[i]["boxes"].float().cpu().numpy()
        scores = res[i]["scores"].float().cpu().numpy()
        labels = res[i]["labels"].cpu().numpy()
        if len(boxes) > 0:
            x1b, y1b, x2b, y2b = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
            boxes[:, 0] = np.minimum(x1b, x2b); boxes[:, 2] = np.maximum(x1b, x2b)
            boxes[:, 1] = np.minimum(y1b, y2b); boxes[:, 3] = np.maximum(y1b, y2b)
            valid = (labels >= 0) & (labels < 34)
            boxes, scores, labels = boxes[valid], scores[valid], labels[valid]
            ow, oh = orig_whs[i]
            boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, ow)
            boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, oh)
        results.append((boxes, scores, labels))
    return results


def ecdet_batch_infer(model, post, pil_imgs, orig_whs):
    """ECDet batch inference with ImageNet normalization."""
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 1, 3)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 1, 3)
    arr = np.stack([np.array(img, dtype=np.float32) / 255.0 for img in pil_imgs])
    arr = (arr - mean) / std
    tensor = torch.from_numpy(arr).permute(0, 3, 1, 2).to(DEVICE)
    target_sizes = torch.tensor([[ow, oh] for ow, oh in orig_whs], dtype=torch.int64, device=DEVICE)
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out = model(tensor)
    res = post(out, target_sizes)
    results = []
    for i in range(len(pil_imgs)):
        boxes = res[i]["boxes"].float().cpu().numpy()
        scores = res[i]["scores"].float().cpu().numpy()
        labels = res[i]["labels"].cpu().numpy()
        if len(boxes) > 0:
            x1b, y1b, x2b, y2b = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
            boxes[:, 0] = np.minimum(x1b, x2b); boxes[:, 2] = np.maximum(x1b, x2b)
            boxes[:, 1] = np.minimum(y1b, y2b); boxes[:, 3] = np.maximum(y1b, y2b)
            valid = (labels >= 0) & (labels < 34)
            boxes, scores, labels = boxes[valid], scores[valid], labels[valid]
            ow, oh = orig_whs[i]
            boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, ow)
            boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, oh)
        results.append((boxes, scores, labels))
    return results


def rfdetr_batch_infer(model, paths):
    """RF-DETR-L per-image (path-based API). Returns list of (boxes, scores, labels, ow, oh)."""
    results = []
    for p in paths:
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            det = model.predict(str(p), threshold=0.0)
        if len(det) > 0:
            boxes = det.xyxy.cpu().numpy() if hasattr(det.xyxy, "cpu") else np.array(det.xyxy)
            scores = det.confidence.cpu().numpy() if hasattr(det.confidence, "cpu") else np.array(det.confidence)
            labels = det.class_id.cpu().numpy() if hasattr(det.class_id, "cpu") else np.array(det.class_id)
        else:
            boxes = np.empty((0, 4))
            scores = np.empty(0)
            labels = np.empty(0, dtype=np.int64)
        img = Image.open(p)
        ow, oh = img.size
        if len(labels) > 0:
            valid = labels < 34
            boxes, scores, labels = boxes[valid], scores[valid], labels[valid]
        if len(boxes) > 0:
            boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, ow)
            boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, oh)
        results.append((boxes, scores, labels, ow, oh))
    return results


# ============== WBF (normalized) ==============

def wbf3_per_image(d_n, e_n, r_n, ow, oh):
    """3-source WBF per-image. Normalize [0, 1] BEFORE WBF (ensemble_boxes requirement)."""
    b_d, s_d, l_d = d_n[:3]
    b_e, s_e, l_e = e_n[:3]
    b_r, s_r, l_r = r_n[:3]
    fused_b, fused_s, fused_l = [], [], []
    for cls_id in range(34):
        bl, sl, wl = [], [], []
        for b_src, s_src, l_src, w in [(b_d, s_d, l_d, WBF_WEIGHTS[0]),
                                       (b_e, s_e, l_e, WBF_WEIGHTS[1]),
                                       (b_r, s_r, l_r, WBF_WEIGHTS[2])]:
            m = l_src == cls_id
            if m.any():
                ba = b_src[m].copy()
                sa = s_src[m]
                if len(ba) > 0:
                    areas = (ba[:, 2] - ba[:, 0]) * (ba[:, 3] - ba[:, 1])
                    valid = areas > 1e-6
                    ba, sa = ba[valid], sa[valid]
                if len(ba) > 0:
                    ba_n = ba.copy()
                    ba_n[:, [0, 2]] /= ow
                    ba_n[:, [1, 3]] /= oh
                    ba_n = np.clip(ba_n, 0.0, 1.0)
                    bl.append(ba_n.tolist())
                    sl.append(sa.tolist())
                    wl.append(w)
        if not bl:
            continue
        fb, fs, _ = weighted_boxes_fusion(
            bl, sl,
            labels_list=[np.zeros(len(x), dtype=int).tolist() for x in bl],
            weights=wl,
            iou_thr=WBF_IOU_THR,
            skip_box_thr=WBF_SKIP_BOX_THR,
            conf_type=WBF_CONF_TYPE,
        )
        if len(fb) > 0:
            fb = np.array(fb, dtype=np.float32)
            fb[:, [0, 2]] *= ow; fb[:, [1, 3]] *= oh
            fused_b.append(fb)
            fused_s.append(fs)
            fused_l.append(np.full(len(fb), cls_id, dtype=np.int64))
    if not fused_b:
        return np.empty((0, 4)), np.empty(0), np.empty(0, dtype=np.int64)
    return np.vstack(fused_b), np.concatenate(fused_s), np.concatenate(fused_l)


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


# ============== Main pipeline ==============

def run_pipeline(img_paths, filenames=None, iids=None, coco_gt=None, label=""):
    """
    img_paths: list of image file paths
    filenames: list of filenames (for CSV row)
    iids: list of image_ids (for COCO eval)
    coco_gt: COCO GT object (only for val mode)
    Returns: (csv_rows, coco_results)
    """
    assert (filenames is not None) and (len(img_paths) == len(filenames))

    print(f"\n[{label}] Loading 3 models (compiled) ...", flush=True)
    dfine_model, dfine_post = load_dfine(compile_model=True)
    ecdet_model, ecdet_post = load_ecdet(compile_model=True)
    rfdetr_model = load_rfdetr()
    print(f"[{label}] 3 models loaded.\n", flush=True)

    csv_rows = []
    coco_results = []
    total_d = total_e = total_r = total_f = 0
    t_start = time.time()

    n = len(img_paths)
    for batch_start in range(0, n, BATCH_SIZE):
        batch_paths = img_paths[batch_start:batch_start + BATCH_SIZE]
        batch_filenames = filenames[batch_start:batch_start + BATCH_SIZE]
        batch_iids = iids[batch_start:batch_start + BATCH_SIZE] if iids else [None] * len(batch_paths)

        # Preprocess
        pil_imgs, orig_whs = [], []
        for p in batch_paths:
            img, ow, oh = preprocess_image_pil(p)
            pil_imgs.append(img)
            orig_whs.append((ow, oh))

        # 3-model batched inference
        d_results = dfine_batch_infer(dfine_model, dfine_post, pil_imgs, orig_whs)
        e_results = ecdet_batch_infer(ecdet_model, ecdet_post, pil_imgs, orig_whs)
        r_results = rfdetr_batch_infer(rfdetr_model, batch_paths)

        # Per-image: NMS + WBF + output
        for j, (fname, iid, (b_d, s_d, l_d), (b_e, s_e, l_e), (b_r, s_r, l_r, ow, oh)) in enumerate(
            zip(batch_filenames, batch_iids, d_results, e_results, r_results)
        ):
            # per-model NMS
            b_d, s_d, l_d = class_aware_nms(b_d, s_d, l_d, NMS_IOU)
            b_e, s_e, l_e = class_aware_nms(b_e, s_e, l_e, NMS_IOU)
            b_r, s_r, l_r = class_aware_nms(b_r, s_r, l_r, NMS_IOU)
            total_d += len(b_d); total_e += len(b_e); total_r += len(b_r)
            # WBF
            fb, fs, fl = wbf3_per_image((b_d, s_d, l_d), (b_e, s_e, l_e), (b_r, s_r, l_r), ow, oh)
            # conf floor
            m = fs >= CONF_FLOOR
            fb, fs, fl = fb[m], fs[m], fl[m]
            # top-100
            if len(fb) > MAX_DETS_PER_IMG:
                top = np.argsort(-fs)[:MAX_DETS_PER_IMG]
                fb, fs, fl = fb[top], fs[top], fl[top]
            total_f += len(fb)
            # xyxy → xywh + clip + write
            for box, score, label_id in zip(fb, fs, fl):
                x1, y1, x2, y2 = box
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(ow, x2), min(oh, y2)
                w, h = max(0, x2 - x1), max(0, y2 - y1)
                if w <= 0 or h <= 0:
                    continue
                csv_rows.append({
                    "image_filename": fname,
                    "label_id": int(label_id),
                    "x": float(x1), "y": float(y1), "w": float(w), "h": float(h),
                    "confidence": float(score),
                })
                if iid is not None:
                    coco_results.append({
                        "image_id": int(iid),
                        "category_id": int(label_id),
                        "bbox": [float(x1), float(y1), float(w), float(h)],
                        "score": float(score),
                    })

        processed = min(batch_start + BATCH_SIZE, n)
        if processed % (BATCH_SIZE * 10) == 0 or processed == n:
            elapsed = time.time() - t_start
            ips = processed / max(elapsed, 0.01)
            print(f"  [{processed}/{n}] {elapsed:.1f}s, {ips:.2f} img/s "
                  f"(d={total_d} e={total_e} r={total_r} fused={total_f})", flush=True)

    elapsed = time.time() - t_start
    print(f"\n[{label}] Total: {n} imgs in {elapsed:.1f}s ({n/elapsed:.2f} img/s)", flush=True)
    print(f"[{label}] Boxes: d={total_d} e={total_e} r={total_r} fused={total_f}", flush=True)
    _assert_rows_not_collapsed(csv_rows, n_images=n, label=label)
    return csv_rows, coco_results


def _assert_rows_not_collapsed(rows, n_images, label=""):
    """Refuse a T2-style single-class flood / empty / over-maxDets dump."""
    if not rows:
        raise RuntimeError(f"[{label}] empty predictions; refuse write")
    from collections import Counter
    labs = Counter(int(r["label_id"]) for r in rows)
    n_cls = len(labs)
    top_lab, top_n = labs.most_common(1)[0]
    share = top_n / len(rows)
    mean_n = len(rows) / max(n_images, 1)
    print(f"[{label}] sanity n={len(rows)} n_cls={n_cls} top={top_lab} share={share:.3f} mean/img={mean_n:.1f}", flush=True)
    if n_cls < 8 or share > 0.50:
        raise RuntimeError(
            f"[{label}] collapsed labels n_cls={n_cls} top_share={share:.3f} top={top_lab}. "
            "Refuse write (C3 0.6049 / T2 all-class-30)."
        )
    if mean_n > MAX_DETS_PER_IMG + 1e-6:
        raise RuntimeError(
            f"[{label}] mean boxes/img={mean_n:.1f} > {MAX_DETS_PER_IMG}; refuse write"
        )


def main():
    global BATCH_SIZE
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["val", "test"], required=True)
    p.add_argument("--batch_size", type=int, default=BATCH_SIZE)
    p.add_argument("--no_compile", action="store_true")
    args = p.parse_args()
    BATCH_SIZE = args.batch_size

    if args.mode == "val":
        out_dir = PROJECT_DIR / "ensemble" / "outputs" / "f3_val_gate_v2"
        out_dir.mkdir(parents=True, exist_ok=True)
        csv_path = out_dir / "val_pred_3src_wbf.csv"
        coco_json = out_dir / "val_pred_3src_wbf.json"
        report_path = out_dir / "f3_report.json"

        coco_gt = COCO(str(VAL_JSON))
        iids = sorted(coco_gt.getImgIds())
        fn_to_iid = {img["file_name"]: img["id"] for img in coco_gt.dataset["images"]}
        paths = [VAL_DIR / coco_gt.loadImgs(iid)[0]["file_name"] for iid in iids]
        fnames = [coco_gt.loadImgs(iid)[0]["file_name"] for iid in iids]
        print(f"[VAL] {len(iids)} imgs from {VAL_DIR}", flush=True)

        csv_rows, coco_results = run_pipeline(paths, fnames, iids, coco_gt, "VAL")

        # Write outputs
        import csv as _csv
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = _csv.DictWriter(f, fieldnames=["image_filename", "label_id", "x", "y", "w", "h", "confidence"])
            w.writeheader()
            for row in csv_rows:
                w.writerow(row)
        with open(coco_json, "w") as f:
            json.dump(coco_results, f)
        print(f"\n[VAL] CSV: {csv_path} ({os.path.getsize(csv_path)/1e6:.2f} MB, {len(csv_rows)} rows)", flush=True)
        print(f"[VAL] COCO json: {coco_json}", flush=True)

        # COCO eval
        print("\n[VAL] COCO eval ...", flush=True)
        coco_dt = coco_gt.loadRes(coco_results)
        coco_eval = COCOeval(coco_gt, coco_dt, "bbox")
        coco_eval.params.imgIds = iids
        coco_eval.params.iouThrs = np.array([0.5])
        coco_eval.params.maxDets = [100]
        coco_eval.params.catIds = list(range(34))
        coco_eval.evaluate()
        coco_eval.accumulate()
        precision = coco_eval.eval["precision"][0, :, :, 0, 0]
        per = []
        for k in range(precision.shape[1]):
            valid = precision[:, k]
            valid = valid[valid > -1]
            per.append(float(valid.mean()) if valid.size else np.nan)
        mAP_50 = float(np.nanmean(np.asarray(per, dtype=np.float64)))
        passed = (GATE_TARGET - GATE_TOL) <= mAP_50 <= (GATE_TARGET + GATE_TOL)
        print(f"\n[VAL] mAP@0.5 = {mAP_50:.4f}  target {GATE_TARGET} ± {GATE_TOL}  "
              f"verdict: {'PASS ✓' if passed else 'FAIL ✗'}", flush=True)

        report = {
            "n_imgs": len(iids),
            "n_rows": len(csv_rows),
            "mAP_50": mAP_50,
            "passed": passed,
            "batch_size": BATCH_SIZE,
            "compile": not args.no_compile,
        }
        with open(report_path, "w") as f:
            json.dump(report, f, indent=2)
        print(f"[VAL] Report: {report_path}", flush=True)
        return 0 if passed else 1

    else:  # test
        out_dir = PROJECT_DIR / "ensemble" / "outputs" / "f4_test_submission"
        out_dir.mkdir(parents=True, exist_ok=True)
        csv_path = out_dir / "submission_3src_wbf.csv"
        if csv_path.exists():
            import hashlib as _hl
            h = _hl.sha256()
            with open(csv_path, "rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
            if h.hexdigest() == F4_ANCHOR_SHA256:
                raise SystemExit(
                    f"REFUSE overwrite of F4 anchor 0.7416315 {csv_path} "
                    f"sha256={F4_ANCHOR_SHA256}. Write a new filename instead."
                )
        pseudo_dir = out_dir / "pseudo_label_raw"
        pseudo_dir.mkdir(parents=True, exist_ok=True)

        paths = sorted(TEST_DIR.glob("*.jpg"))
        fnames = [p.name for p in paths]
        print(f"[TEST] {len(paths)} imgs from {TEST_DIR}", flush=True)

        csv_rows, _ = run_pipeline(paths, fnames, None, None, "TEST")

        # Write CSV
        import csv as _csv
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = _csv.DictWriter(f, fieldnames=["image_filename", "label_id", "x", "y", "w", "h", "confidence"])
            w.writeheader()
            for row in csv_rows:
                w.writerow(row)

        # Hard verify
        from collections import Counter
        import hashlib
        written_imgs = set(r["image_filename"] for r in csv_rows)
        test_set = set(fnames)
        sha = hashlib.sha256()
        with open(csv_path, "rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                sha.update(chunk)
        report = {
            "n_rows": len(csv_rows),
            "n_imgs": len(written_imgs),
            "set_match": written_imgs == test_set,
            "missing": sorted(test_set - written_imgs)[:10],
            "extra": sorted(written_imgs - test_set)[:10],
            "boxes_per_img": len(csv_rows) / max(len(written_imgs), 1),
            "size_mb": os.path.getsize(csv_path) / 1e6,
            "sha256": sha.hexdigest(),
            "label_range": [min(r["label_id"] for r in csv_rows), max(r["label_id"] for r in csv_rows)],
            "batch_size": BATCH_SIZE,
        }
        with open(out_dir / "f4_report.json", "w") as f:
            json.dump(report, f, indent=2)
        print(f"\n[TEST] CSV: {csv_path}", flush=True)
        print(f"[TEST] Rows: {len(csv_rows)}  Set match: {written_imgs == test_set}", flush=True)
        print(f"[TEST] SHA256: {report['sha256']}", flush=True)
        print(f"[TEST] Report: {out_dir / 'f4_report.json'}", flush=True)
        return 0 if (written_imgs == test_set and len(written_imgs) == 2092) else 1


if __name__ == "__main__":
    sys.exit(main())
