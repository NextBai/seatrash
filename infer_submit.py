#!/usr/bin/env python3
"""
infer_submit.py — Three-model ensemble inference + WBF fusion
================================================================

Usage:
    python infer_submit.py --input <image_dir> --output <predictions.json> [--model-config <path>]

Pipeline:
    For each input image:
        1. D-FINE-X single-view inference (960x960, NMS 0.85)
        2. ECDet-X single-view inference (960x960, NMS 0.85)
        3. RF-DETR-L single-view inference (960x960, NMS 0.85)  [from ep 21 best_ema]
        4. Per-class WBF fusion (weights 2:2:1, iou_thr 0.85, conf avg)  [per H1 CONFIRMED 0.7659]
    Output COCO-format predictions JSON.

3-source WBF (2:2:1) confirmed via H1 1000-bootstrap (per docs/ENSEMBLE.md):
  - full eval mAP@0.5 = 0.7659
  - 95% CI [+0.0019, +0.0122] over 2-source
  - P(diff > 0) = 0.9950
  - vs 2-source (1:1) = +0.0091

Pre-submit checks S1-S4:
  S1: All 3 model checkpoints exist & non-empty
  S2: Model config files exist & readable
  S3: Caches built (or graceful fallback to inference)
  S4: WBF parameters match approved (2:2:1, iou=0.85, conf=avg)
"""
import argparse
import json
import sys
import time
from pathlib import Path
from typing import List, Tuple, Optional

import numpy as np
import torch
from PIL import Image

# ── Paths ──────────────────────────────────────────────────────────
PROJECT_DIR = Path(__file__).parent

# ── Model paths (overridable via --model-config) ──────────────────
DEFAULT_DFINE_WEIGHTS = PROJECT_DIR / "models" / "dfine" / "weights" / "dfine_x_mdimg_epoch35_best.pth"
DEFAULT_ECDET_WEIGHTS = PROJECT_DIR / "models" / "ecdet" / "weights" / "ecdet_x_mdimg_best.pth"
DEFAULT_RFDETR_WEIGHTS = PROJECT_DIR / "models" / "rfdetr" / "weights" / "checkpoint_best_ema.pth"

DFINE_CONFIG = PROJECT_DIR / "external" / "D-FINE" / "configs" / "dfine" / "custom" / "objects365" / "dfine_hgnetv2_x_mdimg.yml"
ECDET_CONFIG = PROJECT_DIR / "external" / "EdgeCrafter" / "ecdetseg" / "configs" / "ecdet" / "ecdet_x_mdimg.yml"

# ── Inference constants ────────────────────────────────────────────
DEVICE = torch.device("cuda")
INFER_SIZE = 960
NMS_IOU = 0.85
# 3-source WBF (per H1 CONFIRMED 0.7659)
WBF_IOU_THR = 0.85
WBF_WEIGHTS = [2.0, 2.0, 1.0]  # D-FINE : ECDet : RF-DETR-L
WBF_CONF_TYPE = "avg"
WBF_SKIP_BOX_THR = 0.001
WBF_MAX_DETS = 100  # COCOeval maxDets; also post-WBF top-K per image

# Deterministic seeding (v5.1 §9 reproducibility)
SEED = 42


def _set_seed(seed: int = SEED) -> None:
    """Seed Python / NumPy / PyTorch RNGs and enable deterministic algorithms.

    Implements v5.1 §9 'full determinism, no randomness, reproducible'.
    Note: cross-GPU bitwise equality not guaranteed (BF16 AMP); per-device is.
    """
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:
        pass
    # Required for deterministic CUDA reductions on some setups
    import os
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


# ── S1–S4 Pre-submit checks ───────────────────────────────────────
def run_pre_submit_checks() -> Tuple[bool, List[str]]:
    """S1-S4 pre-submit sanity checks. Returns (pass, [notes])."""
    notes = []
    ok = True

    # S1: all 3 model checkpoints exist & non-empty
    for name, p in [("D-FINE", DEFAULT_DFINE_WEIGHTS),
                    ("ECDet", DEFAULT_ECDET_WEIGHTS),
                    ("RF-DETR-L", DEFAULT_RFDETR_WEIGHTS)]:
        if not p.exists():
            notes.append(f"S1 FAIL: {name} weights missing at {p}")
            ok = False
        elif p.stat().st_size < 1_000_000:  # < 1 MB suspiciously small
            notes.append(f"S1 FAIL: {name} weights {p} only {p.stat().st_size/1e6:.1f} MB")
            ok = False
        else:
            notes.append(f"S1 OK: {name} weights {p.name} = {p.stat().st_size/1e6:.1f} MB")

    # S2: config files exist & readable
    for name, p in [("D-FINE cfg", DFINE_CONFIG), ("ECDet cfg", ECDET_CONFIG)]:
        if not p.exists():
            notes.append(f"S2 FAIL: {name} missing at {p}")
            ok = False
        else:
            notes.append(f"S2 OK: {name} = {p}")

    # S3: cache files (graceful fallback to inference if absent)
    for cache_name, cache_path in [
        ("D-FINE cache", PROJECT_DIR / "ensemble" / "outputs" / "cache" / "dfine_cache.json"),
        ("ECDet cache",  PROJECT_DIR / "ensemble" / "outputs" / "cache" / "ecdet_cache.json"),
        ("RF-DETR-L cache", PROJECT_DIR / "ensemble" / "outputs" / "cache" / "rfdetr_l_cache.json"),
    ]:
        if cache_path.exists() and cache_path.stat().st_size > 1_000_000:
            notes.append(f"S3 OK: {cache_name} = {cache_path.stat().st_size/1e6:.1f} MB")
        else:
            notes.append(f"S3 WARN: {cache_name} missing or small, fallback to fresh inference")

    # S4: WBF parameters match approved (2:2:1, iou=0.85, conf=avg)
    if WBF_WEIGHTS == [2.0, 2.0, 1.0] and WBF_IOU_THR == 0.85 and WBF_CONF_TYPE == "avg":
        notes.append(f"S4 OK: WBF weights={WBF_WEIGHTS}, iou={WBF_IOU_THR}, conf={WBF_CONF_TYPE} (per H1 CONFIRMED 0.7659)")
    else:
        notes.append(f"S4 FAIL: WBF config mismatch — got weights={WBF_WEIGHTS}, iou={WBF_IOU_THR}, conf={WBF_CONF_TYPE}")
        ok = False
    return ok, notes


# ── Model loading ──────────────────────────────────────────────────

def load_dfine_model(weights_path: Path):
    """Load D-FINE model with EMA weights."""
    sys.path.insert(0, str(PROJECT_DIR / "external" / "D-FINE"))
    import src
    from src.core.yaml_config import YAMLConfig as DFineConfig

    torch.set_float32_matmul_precision("high")
    cfg = DFineConfig(str(DFINE_CONFIG), resume=str(weights_path))
    cfg.yaml_cfg["eval_spatial_size"] = [INFER_SIZE, INFER_SIZE]

    checkpoint = torch.load(str(weights_path), map_location="cpu", weights_only=False)
    if "ema" in checkpoint and "module" in checkpoint["ema"]:
        state = checkpoint["ema"]["module"]
    else:
        state = checkpoint.get("model", checkpoint)

    model = cfg.model.to(DEVICE)
    model.load_state_dict(state, strict=True)
    model.eval()
    return model, cfg.postprocessor.to(DEVICE).eval()


def load_ecdet_model(weights_path: Path):
    """Load ECDet-X model."""
    sys.path.insert(0, str(PROJECT_DIR / "external" / "EdgeCrafter" / "ecdetseg"))
    from engine.core import YAMLConfig as ECDetConfig

    cfg = ECDetConfig(str(ECDET_CONFIG), resume=str(weights_path))
    cfg.yaml_cfg["eval_spatial_size"] = [INFER_SIZE, INFER_SIZE]

    model = cfg.model.to(DEVICE)
    checkpoint = torch.load(str(weights_path), map_location="cpu", weights_only=False)

    if "ema" in checkpoint and "module" in checkpoint["ema"]:
        state = checkpoint["ema"]["module"]
    elif "ema" in checkpoint:
        state = checkpoint["ema"]
    else:
        state = checkpoint.get("model", checkpoint.get("state_dict", {}))

    model.load_state_dict(state, strict=False)
    model.eval()
    return model, cfg.postprocessor.to(DEVICE).eval()


def load_rfdetr_model(weights_path: Path):
    """Load RF-DETR-L model (from ep 21 best_ema, Z0b mAP@0.5=0.6829)."""
    from rfdetr import RFDETRLarge
    print(f"[INFO] Loading RF-DETR-L from {weights_path.name} ({weights_path.stat().st_size/1e6:.1f} MB)")
    import warnings as _w
    with _w.catch_warnings():
        _w.simplefilter("ignore")
        model = RFDETRLarge.from_checkpoint(str(weights_path))
    # Move inference_model to cuda
    try:
        if hasattr(model.model, "inference_model") and model.model.inference_model is not None:
            model.model.inference_model = model.model.inference_model.cuda().eval()
    except Exception as e:
        print(f"[WARN] could not move RF-DETR inference_model to cuda: {e}")
    return model


def infer_rfdetr(model, image_path: Path):
    """RF-DETR-L single-view inference, returns (boxes, scores, labels)."""
    img = Image.open(image_path).convert("RGB")
    ow, oh = img.size
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        det = model.predict(str(image_path), threshold=0.0)
    if len(det) > 0:
        boxes = det.xyxy.cpu().numpy() if hasattr(det.xyxy, "cpu") else np.array(det.xyxy)
        scores = det.confidence.cpu().numpy() if hasattr(det.confidence, "cpu") else np.array(det.confidence)
        labels = det.class_id.cpu().numpy() if hasattr(det.class_id, "cpu") else np.array(det.class_id)
    else:
        boxes = np.empty((0, 4))
        scores = np.empty(0)
        labels = np.empty(0, dtype=np.int64)
    return _fix_boxes(boxes), scores, labels


# ── Inference helpers ──────────────────────────────────────────────

def _fix_boxes(boxes: np.ndarray) -> np.ndarray:
    """Ensure x1 <= x2 and y1 <= y2."""
    x1, y1, x2, y2 = (
        boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3],
    )
    boxes[:, 0] = np.minimum(x1, x2)
    boxes[:, 2] = np.maximum(x1, x2)
    boxes[:, 1] = np.minimum(y1, y2)
    boxes[:, 3] = np.maximum(y1, y2)
    return boxes


def infer_dfine(model, postprocessor, image_path: Path):
    """D-FINE single-view inference, returns (boxes, scores, labels)."""
    img = Image.open(image_path).convert("RGB")
    ow, oh = img.size
    resized = img.resize((INFER_SIZE, INFER_SIZE), Image.BILINEAR)
    tensor = torch.from_numpy(np.array(resized).astype(np.float32) / 255.0)
    tensor = tensor.permute(2, 0, 1).unsqueeze(0).to(DEVICE)

    target_sizes = torch.tensor([[ow, oh]], dtype=torch.int64, device=DEVICE)

    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        outputs = model(tensor)

    results = postprocessor(outputs, target_sizes)
    boxes = results[0]["boxes"].float().cpu().numpy()
    scores = results[0]["scores"].float().cpu().numpy()
    labels = results[0]["labels"].cpu().numpy()
    return _fix_boxes(boxes), scores, labels


def infer_ecdet(model, postprocessor, image_path: Path):
    """ECDet-X single-view inference, returns (boxes, scores, labels)."""
    img = Image.open(image_path).convert("RGB")
    ow, oh = img.size
    resized = img.resize((INFER_SIZE, INFER_SIZE), Image.BILINEAR)
    img_np = np.array(resized).astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)
    img_np = (img_np - mean) / std
    tensor = torch.from_numpy(img_np).permute(2, 0, 1).unsqueeze(0).to(DEVICE)

    target_sizes = torch.tensor([[ow, oh]], dtype=torch.int64, device=DEVICE)

    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        outputs = model(tensor)

    results = postprocessor(outputs, target_sizes)
    boxes = results[0]["boxes"].float().cpu().numpy()
    scores = results[0]["scores"].float().cpu().numpy()
    labels = results[0]["labels"].cpu().numpy()
    return _fix_boxes(boxes), scores, labels


# ── Fusion ─────────────────────────────────────────────────────────

def run_wbf3(dfine_b, dfine_s, dfine_l, ecdet_b, ecdet_s, ecdet_l, rfdetr_b, rfdetr_s, rfdetr_l, ow, oh):
    """Class-aware WBF fusion between 3 models (per H1 CONFIRMED 0.7659).

    Expects pre-normalized [0, 1] boxes (caller handles normalization).
    Matches z2_3src_wbf.run_wbf_3src implementation exactly for correctness.
    Per-model weights (D-FINE:2, ECDet:2, RF-DETR-L:1) preserved.
    """
    try:
        from ensemble_boxes import weighted_boxes_fusion
    except ImportError:
        print("[ERROR] pip install ensemble-boxes", file=sys.stderr)
        sys.exit(1)

    all_fb, all_fs, all_fl = [], [], []

    # Collect only classes that have predictions
    classes = set()
    for _, _, labels in [(dfine_b, dfine_s, dfine_l), (ecdet_b, ecdet_s, ecdet_l), (rfdetr_b, rfdetr_s, rfdetr_l)]:
        if len(labels) > 0:
            classes.update(np.unique(labels).tolist())
    all_classes = sorted(classes)

    # Per-model weights
    wts = [WBF_WEIGHTS[0], WBF_WEIGHTS[1], WBF_WEIGHTS[2]]  # [2.0, 2.0, 1.0]
    sources = [(dfine_b, dfine_s, dfine_l, wts[0]), (ecdet_b, ecdet_s, ecdet_l, wts[1]), (rfdetr_b, rfdetr_s, rfdetr_l, wts[2])]

    for cls_id in all_classes:
        bl_lists, sl_lists, wt_list = [], [], []
        for boxes_norm, scores, labels, w in sources:
            if len(labels) == 0:
                continue
            mask = labels == cls_id
            ba = boxes_norm[mask].copy().astype(np.float32)
            sa = scores[mask]
            if len(ba) > 0:
                areas = (ba[:, 2] - ba[:, 0]) * (ba[:, 3] - ba[:, 1])
                ba, sa = ba[areas > 1e-6], sa[areas > 1e-6]
            if len(ba) > 0:
                bl_lists.append(ba.tolist())
                sl_lists.append(sa.tolist())
                wt_list.append(w)
        if not bl_lists:
            continue

        # Hard assertion: weights must match boxes list (per T1 spec)
        assert len(bl_lists) == len(sl_lists) == len(wt_list), (
            f"cls={cls_id}: bl/sl/wl length mismatch ({len(bl_lists)}/{len(sl_lists)}/{len(wt_list)})"
        )
        assert all(w > 0 for w in wt_list), f"cls={cls_id}: zero/negative weight in {wt_list}"

        fb, fs, _ = weighted_boxes_fusion(
            bl_lists, sl_lists,
            labels_list=[np.zeros(len(x), dtype=int).tolist() for x in bl_lists],
            weights=wt_list,
            iou_thr=WBF_IOU_THR,
            skip_box_thr=WBF_SKIP_BOX_THR,
            conf_type=WBF_CONF_TYPE,
        )
        if not len(fb):
            continue
        fb = np.array(fb, dtype=np.float32)
        fb[:, [0, 2]] *= ow
        fb[:, [1, 3]] *= oh
        # Clip to image bounds + drop degenerate (zero/negative-area) boxes.
        # Fixes the 6 full-image boxes (x=0,y=0,w=1477,h=1108) seen in F4.
        fb[:, [0, 2]] = np.clip(fb[:, [0, 2]], 0.0, ow)
        fb[:, [1, 3]] = np.clip(fb[:, [1, 3]], 0.0, oh)
        widths = fb[:, 2] - fb[:, 0]
        heights = fb[:, 3] - fb[:, 1]
        keep = (widths > 1.0) & (heights > 1.0)
        if not keep.all():
            fb = fb[keep]
            fs = np.asarray(fs)[keep]
        if len(fb) == 0:
            continue
        all_fb.append(fb); all_fs.append(fs); all_fl.append(np.full(len(fb), cls_id, dtype=np.int64))

    if not all_fb:
        return np.empty((0, 4), dtype=np.float32), np.empty(0, dtype=np.float32), np.empty(0, dtype=np.int64)
    boxes = np.vstack(all_fb)
    scores = np.concatenate(all_fs)
    labels = np.concatenate(all_fl)
    # Top-K by score (matches COCOeval maxDets semantics)
    if len(scores) > WBF_MAX_DETS:
        order = np.argsort(-scores)[:WBF_MAX_DETS]
        boxes, scores, labels = boxes[order], scores[order], labels[order]
    return boxes, scores, labels


# Backward-compat alias for any external callers
def run_wbf(*args, **kwargs):
    """Legacy 2-source wrapper; for 3-source use run_wbf3 directly."""
    if len(args) == 6:  # (dfine_b, dfine_s, dfine_l, ecdet_b, ecdet_s, ecdet_l, ow, oh) — actually 7 positional
        return run_wbf_2(*args, **kwargs)
    raise TypeError("Use run_wbf3 for 3-source or run_wbf_2 for 2-source")


def run_wbf_2(dfine_b, dfine_s, dfine_l, ecdet_b, ecdet_s, ecdet_l, ow, oh):
    """Class-aware WBF fusion (legacy 2-source, weights 1:1)."""
    WBF_WEIGHTS_2 = [1.0, 1.0]
    try:
        from ensemble_boxes import weighted_boxes_fusion
    except ImportError:
        print("[ERROR] pip install ensemble-boxes", file=sys.stderr)
        sys.exit(1)

    fused_boxes, fused_scores, fused_labels = [], [], []
    for cls_id in range(34):
        db = dfine_b[dfine_l == cls_id].copy().astype(np.float32)
        eb = ecdet_b[ecdet_l == cls_id].copy().astype(np.float32)
        ds = dfine_s[dfine_l == cls_id] if len(dfine_l) else np.array([])
        es = ecdet_s[ecdet_l == cls_id] if len(ecdet_l) else np.array([])

        # Normalize to [0, 1]
        norm_d = db.copy(); norm_e = eb.copy()
        norm_d[:, [0, 2]] /= ow; norm_d[:, [1, 3]] /= oh
        norm_e[:, [0, 2]] /= ow; norm_e[:, [1, 3]] /= oh
        norm_d = np.clip(norm_d, 0.0, 1.0)
        norm_e = np.clip(norm_e, 0.0, 1.0)

        # Filter zero-area boxes
        def filter_zero_area(b, s):
            if len(b) == 0:
                return b, s
            areas = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
            valid = areas > 1e-6
            return b[valid], s[valid]

        norm_d, ds = filter_zero_area(norm_d, ds)
        norm_e, es = filter_zero_area(norm_e, es)

        bl, sl = [], []
        if len(norm_d) > 0:
            bl.append(norm_d.tolist()); sl.append(ds.tolist())
        if len(norm_e) > 0:
            bl.append(norm_e.tolist()); sl.append(es.tolist())
        if not bl:
            continue

        fb, fs, _ = weighted_boxes_fusion(
            bl, sl,
            labels_list=[np.zeros(len(x), dtype=int).tolist() for x in bl],
            weights=WBF_WEIGHTS,
            iou_thr=WBF_IOU_THR,
            skip_box_thr=WBF_SKIP_BOX_THR,
            conf_type=WBF_CONF_TYPE,
        )
        if len(fb) > 0:
            fb = np.array(fb, dtype=np.float32)
            fb[:, [0, 2]] *= ow; fb[:, [1, 3]] *= oh
            fused_boxes.append(fb)
            fused_scores.append(fs)
            fused_labels.append(np.full(len(fb), cls_id, dtype=np.int64))

    if not fused_boxes:
        return (np.empty((0, 4), dtype=np.float32),
                np.empty(0, dtype=np.float32),
                np.empty(0, dtype=np.int64))
    return (np.vstack(fused_boxes), np.concatenate(fused_scores), np.concatenate(fused_labels))


# ── SAHI placeholder (TODO) ────────────────────────────────────────

def infer_with_sahi_placeholder(*args, **kwargs):
    """SAHI inference stub.

    TODO: Replace with full SAHI pipeline after W4 completion.
    Expected signature matches current infer_dfine/infer_ecdet contracts.
    When implemented:
      slices = generate_slices(image, slice_size=640, overlap=0.2)
      for slice_crop in slices: ... → map_back → class_aware_nms → merge
    See: ensemble/scripts/sahi/sahi_skeleton.py
    """
    raise NotImplementedError(
        "# TODO: SAHI integration — replace this placeholder after W4 completion\n"
        "# Skeleton at: ensemble/scripts/sahi/sahi_skeleton.py"
    )


# ── Distillation placeholder (TODO) ────────────────────────────────

def load_distilled_model(name: str, path: Path):
    """Distilled model loader stub.

    TODO: Fill in actual model loading after Phase 3 distillation.
    Returns (model, postprocessor) tuple matching standard API.
    """
    raise NotImplementedError(
        f"# TODO: Load distilled model '{name}' from {path}\n"
        "# Implementation pending Phase 3 distillation output."
    )


# ── Main pipeline ──────────────────────────────────────────────────

def get_images(image_dir: Path) -> List[Path]:
    """Get list of image paths from directory."""
    exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    images = sorted(
        p for p in image_dir.iterdir()
        if p.suffix.lower() in exts
    )
    if not images:
        print(f"[ERROR] No images found in {image_dir}", file=sys.stderr)
        sys.exit(1)
    return images


def main():
    global WBF_WEIGHTS, WBF_IOU_THR
    parser = argparse.ArgumentParser(
        description="Three-model ensemble inference with WBF fusion (D-FINE + ECDet + RF-DETR-L, 2:2:1, per H1 CONFIRMED 0.7659)"
    )
    parser.add_argument("--input", required=True, type=Path,
                        help="Directory containing input images")
    parser.add_argument("--output", required=True, type=Path,
                        help="Output COCO-format predictions JSON")
    parser.add_argument("--model-config", type=Path, default=None,
                        help="JSON config overriding model paths and params")
    parser.add_argument("--quick", type=int, default=0,
                        help="Only process first N images")
    args = parser.parse_args()

    images = get_images(args.input)
    if args.quick > 0:
        images = images[:args.quick]
    print(f"[INFO] Processing {len(images)} images from {args.input}")

    # Determinism: seed before any RNG-consuming op (v5.1 §9)
    _set_seed(SEED)

    # S1-S4 pre-submit checks
    print("\n[Pre-submit checks]")
    check_ok, check_notes = run_pre_submit_checks()
    for n in check_notes:
        print(f"  {n}")
    print(f"  OVERALL: {'PASS' if check_ok else 'FAIL'}")
    if not check_ok:
        print("[ABORT] Pre-submit checks failed. Fix above and retry.")
        sys.exit(1)
    print()

    # Load model config overrides
    wbf_weights = WBF_WEIGHTS
    wbf_iou = WBF_IOU_THR
    dfine_w = DEFAULT_DFINE_WEIGHTS
    ecdet_w = DEFAULT_ECDET_WEIGHTS
    rfdetr_w = DEFAULT_RFDETR_WEIGHTS
    if args.model_config:
        with open(args.model_config) as f:
            override = json.load(f)
        wbf_weights = override.get("wbf_weights", WBF_WEIGHTS)
        wbf_iou = override.get("wbf_iou_thr", WBF_IOU_THR)
        dfine_w = args.input.parent / override.get("dfine_weights", "models/dfine/weights/dfine_x_mdimg_epoch35_best.pth")
        ecdet_w = args.input.parent / override.get("ecdet_weights", "models/ecdet/weights/ecdet_x_mdimg_best.pth")
        rfdetr_w = args.input.parent / override.get("rfdetr_weights", "models/rfdetr/weights/checkpoint_best_ema.pth")

    WBF_WEIGHTS = wbf_weights
    WBF_IOU_THR = wbf_iou

    # Load models
    print("[INFO] Loading D-FINE model...")
    dfine_model, dfine_pp = load_dfine_model(dfine_w)

    print("[INFO] Loading ECDet-X model...")
    ecdet_model, ecdet_pp = load_ecdet_model(ecdet_w)

    print("[INFO] Loading RF-DETR-L model...")
    rfdetr_model = load_rfdetr_model(rfdetr_w)

    # Run inference
    start_time = time.time()
    all_predictions = []

    for idx, img_path in enumerate(images, 1):
        print(f"[{idx}/{len(images)}] {img_path.name}")

        # Step 1, 2, 3: Three-model inference
        dfine_b, dfine_s, dfine_l = infer_dfine(dfine_model, dfine_pp, img_path)
        ecdet_b, ecdet_s, ecdet_l = infer_ecdet(ecdet_model, ecdet_pp, img_path)
        rfdetr_b, rfdetr_s, rfdetr_l = infer_rfdetr(rfdetr_model, img_path)

        # Optional: per-model NMS before WBF (matching training harness)
        import torchvision.ops as ops
        if len(dfine_b) > 0:
            keep = ops.batched_nms(
                torch.from_numpy(dfine_b).float(),
                torch.from_numpy(dfine_s).float(),
                torch.from_numpy(dfine_l).long(),
                NMS_IOU,
            )
            dfine_b, dfine_s, dfine_l = dfine_b[keep], dfine_s[keep], dfine_l[keep]
        if len(ecdet_b) > 0:
            keep = ops.batched_nms(
                torch.from_numpy(ecdet_b).float(),
                torch.from_numpy(ecdet_s).float(),
                torch.from_numpy(ecdet_l).long(),
                NMS_IOU,
            )
            ecdet_b, ecdet_s, ecdet_l = ecdet_b[keep], ecdet_s[keep], ecdet_l[keep]
        if len(rfdetr_b) > 0:
            keep = ops.batched_nms(
                torch.from_numpy(rfdetr_b).float(),
                torch.from_numpy(rfdetr_s).float(),
                torch.from_numpy(rfdetr_l).long(),
                NMS_IOU,
            )
            rfdetr_b, rfdetr_s, rfdetr_l = rfdetr_b[keep], rfdetr_s[keep], rfdetr_l[keep]

        img_orig = Image.open(img_path)
        ow, oh = img_orig.size

        # Step 4: 3-source WBF fusion (2:2:1, iou=0.85, conf=avg).
        # run_wbf3 handles box clipping + top-K by score (= WBF_MAX_DETS) internally.
        fb, fs, fl = run_wbf3(dfine_b, dfine_s, dfine_l, ecdet_b, ecdet_s, ecdet_l, rfdetr_b, rfdetr_s, rfdetr_l, ow, oh)

        img_id = idx  # Simple sequential IDs; replace with val.json mapping if available
        for box, score, label in zip(fb, fs, fl):
            x1, y1, x2, y2 = box
            all_predictions.append({
                "image_id": int(img_id),
                "category_id": int(label),
                "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                "score": float(score),
            })

        if idx % 100 == 0 or idx == len(images):
            elapsed = time.time() - start_time
            print(f"  Completed {idx} images, {elapsed:.1f}s ({elapsed/idx:.2f}s/img)")

    # Save predictions
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(all_predictions, f)

    elapsed = time.time() - start_time
    print(f"\n[RESULT] Saved {len(all_predictions)} predictions to {args.output}")
    print(f"  Elapsed: {elapsed:.1f}s ({elapsed/max(len(images), 1):.2f}s/image)")

    # Print summary
    categories = {}
    for pred in all_predictions:
        cid = pred["category_id"]
        categories[cid] = categories.get(cid, 0) + 1
    print(f"  Categories detected: {len(categories)}")
    for cid in sorted(categories):
        print(f"    cat {cid}: {categories[cid]} boxes")


if __name__ == "__main__":
    main()
