"""T2: 測試集推論 (2092 圖 × 3 模型) + WBF 2:2:1 + pseudo_label_raw 封存.

Per user T2 spec:
  - 2092 圖 × 3 模型 (D-FINE-X + ECDet-X + RF-DETR-L ep21 EMA) + WBF [2,2,1]
  - 同時封存三模型原始預測與融合結果 (含分數) 至 pseudo_label_raw/
  - Phase 5 原材料

Output:
  - pseudo_label_raw/dfine_preds.json (per-image raw preds)
  - pseudo_label_raw/ecdet_preds.json
  - pseudo_label_raw/rfdetr_preds.json
  - pseudo_label_raw/fused_wbf_2-2-1_preds.json
  - no test CSV (C3 0.6049: do not emit from this raw path)
"""
import sys
import os
import io as _pwu
import json
import time
import hashlib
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

# 路徑一律倉庫相對，並留環境變數覆寫點（說明見 docs/reproduction.md）
REPO_ROOT = Path(__file__).resolve().parents[3]

PROJECT_DIR = Path(__file__).resolve().parents[3]
TEST_DIR = Path(os.environ.get("SEATRASH_TEST_DIR", str(REPO_ROOT / "data" / "prelim_test_set")))
WEIGHTS_DIR = PROJECT_DIR / "models"
RF_CKPT = PROJECT_DIR / "models" / "rfdetr" / "weights" / "checkpoint_best_ema.pth"
OUTPUT_DIR = PROJECT_DIR / "ensemble" / "outputs" / "t2_test_inference"
PSEUDO_DIR = OUTPUT_DIR / "pseudo_label_raw"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
PSEUDO_DIR.mkdir(parents=True, exist_ok=True)

# Actual paths (verified)
DFINE_CONFIG = PROJECT_DIR / "external" / "D-FINE" / "configs" / "dfine" / "custom" / "objects365" / "dfine_hgnetv2_x_mdimg.yml"
DFINE_WEIGHTS = WEIGHTS_DIR / "dfine" / "weights" / "dfine_x_mdimg_epoch35_best.pth"
ECDET_CONFIG = PROJECT_DIR / "external" / "EdgeCrafter" / "ecdetseg" / "configs" / "ecdet" / "ecdet_x_mdimg.yml"
ECDET_WEIGHTS = WEIGHTS_DIR / "ecdet" / "weights" / "ecdet_x_mdimg_best.pth"

NMS_IOU = 0.85
WBF_IOU_THR = 0.85
WBF_SKIP_BOX_THR = 0.001
WBF_CONF_TYPE = "avg"
WBF_WEIGHTS = [2.0, 2.0, 1.0]
CONF_FLOOR = 0.001
MAX_DETS_PER_IMG = 100
INFER_SIZE = 960
DEVICE = torch.device("cuda")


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


def load_dfine():
    """D-FINE with manual EMA loading (per ensemble_dfine_ecdet.py:64-82)."""
    sys.path.insert(0, str(PROJECT_DIR / "external" / "D-FINE"))
    import src
    from src.core.yaml_config import YAMLConfig as DFineConfig
    cfg = DFineConfig(
        str(DFINE_CONFIG),
        resume=str(DFINE_WEIGHTS),
    )
    cfg.yaml_cfg["eval_spatial_size"] = [INFER_SIZE, INFER_SIZE]
    torch.set_float32_matmul_precision("high")
    # Manually load EMA weights (DFineConfig(resume=) auto-load doesn't get EMA)
    checkpoint = torch.load(str(DFINE_WEIGHTS), map_location="cpu", weights_only=False)
    if "ema" in checkpoint and "module" in checkpoint["ema"]:
        state = checkpoint["ema"]["module"]
        print("[load_dfine] loaded EMA weights", flush=True)
    else:
        state = checkpoint.get("model", checkpoint)
        print("[load_dfine] WARN: EMA not found, using model weights", flush=True)
    model = cfg.model.to(DEVICE)
    model.load_state_dict(state, strict=True)
    model.eval()
    post = cfg.postprocessor.to(DEVICE).eval()
    return model, post


def load_ecdet():
    """ECDet with manual EMA loading (per ensemble_dfine_ecdet.py:130-178)."""
    sys.path.insert(0, str(PROJECT_DIR / "external" / "EdgeCrafter" / "ecdetseg"))
    from engine.core import YAMLConfig as ECDetConfig
    cfg = ECDetConfig(
        str(ECDET_CONFIG),
        resume=str(ECDET_WEIGHTS),
    )
    checkpoint = torch.load(str(ECDET_WEIGHTS), map_location="cpu", weights_only=False)
    if "ema" in checkpoint and "module" in checkpoint["ema"]:
        state_dict = checkpoint["ema"]["module"]
        print("[load_ecdet] loaded EMA weights", flush=True)
    elif "ema" in checkpoint:
        state_dict = checkpoint["ema"]
        print("[load_ecdet] loaded EMA weights (no module wrapper)", flush=True)
    else:
        state_dict = checkpoint.get("model", checkpoint.get("state_dict", {}))
        print("[load_ecdet] WARN: EMA not found, using model/state_dict", flush=True)
    model = cfg.model.to(DEVICE)
    try:
        model.load_state_dict(state_dict, strict=True)
    except RuntimeError:
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        if missing:
            print(f"[load_ecdet] WARN missing={len(missing)}", flush=True)
        if unexpected:
            print(f"[load_ecdet] WARN unexpected={len(unexpected)}", flush=True)
    model.eval()
    post = cfg.postprocessor.to(DEVICE).eval()
    return model, post


def load_rfdetr():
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


def infer_dfine(model, post, img_path):
    img = Image.open(img_path).convert("RGB")
    ow, oh = img.size
    resized = img.resize((INFER_SIZE, INFER_SIZE), Image.BILINEAR)
    arr = np.array(resized).astype(np.float32) / 255.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(DEVICE)
    target_sizes = torch.tensor([[ow, oh]], dtype=torch.int64, device=DEVICE)
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out = model(tensor)
    res = post(out, target_sizes)
    boxes = res[0]["boxes"].float().cpu().numpy()
    scores = res[0]["scores"].float().cpu().numpy()
    labels = res[0]["labels"].cpu().numpy()
    if len(boxes) > 0:
        x1b, y1b, x2b, y2b = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
        boxes[:, 0] = np.minimum(x1b, x2b); boxes[:, 2] = np.maximum(x1b, x2b)
        boxes[:, 1] = np.minimum(y1b, y2b); boxes[:, 3] = np.maximum(y1b, y2b)
        # F2: filter invalid labels (< 0 or >= 34) + clip coords
        valid = (labels >= 0) & (labels < 34)
        boxes, scores, labels = boxes[valid], scores[valid], labels[valid]
        boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, ow)
        boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, oh)
    return boxes, scores, labels, ow, oh


def infer_ecdet(model, post, img_path):
    img = Image.open(img_path).convert("RGB")
    ow, oh = img.size
    resized = img.resize((INFER_SIZE, INFER_SIZE), Image.BILINEAR)
    arr = np.array(resized).astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)
    arr = (arr - mean) / std
    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(DEVICE)
    target_sizes = torch.tensor([[ow, oh]], dtype=torch.int64, device=DEVICE)
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out = model(tensor)
    res = post(out, target_sizes)
    boxes = res[0]["boxes"].float().cpu().numpy()
    scores = res[0]["scores"].float().cpu().numpy()
    labels = res[0]["labels"].cpu().numpy()
    if len(boxes) > 0:
        x1b, y1b, x2b, y2b = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
        boxes[:, 0] = np.minimum(x1b, x2b); boxes[:, 2] = np.maximum(x1b, x2b)
        boxes[:, 1] = np.minimum(y1b, y2b); boxes[:, 3] = np.maximum(y1b, y2b)
        # F2: filter invalid labels + clip coords
        valid = (labels >= 0) & (labels < 34)
        boxes, scores, labels = boxes[valid], scores[valid], labels[valid]
        boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, ow)
        boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, oh)
    return boxes, scores, labels, ow, oh


def infer_rfdetr(model, img_path):
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        det = model.predict(str(img_path), threshold=0.0)
    if len(det) > 0:
        boxes = det.xyxy.cpu().numpy() if hasattr(det.xyxy, "cpu") else np.array(det.xyxy)
        scores = det.confidence.cpu().numpy() if hasattr(det.confidence, "cpu") else np.array(det.confidence)
        labels = det.class_id.cpu().numpy() if hasattr(det.class_id, "cpu") else np.array(det.class_id)
    else:
        boxes = np.empty((0, 4))
        scores = np.empty(0)
        labels = np.empty(0, dtype=np.int64)
    img = Image.open(img_path)
    ow, oh = img.size
    # F2: filter label >= 34 (RF-DETR 90-class head bleeds class 34)
    if len(labels) > 0:
        valid_lbl = labels < 34
        boxes, scores, labels = boxes[valid_lbl], scores[valid_lbl], labels[valid_lbl]
    # F2: clip coords to [0, W/H]
    if len(boxes) > 0:
        boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, ow)
        boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, oh)
    return boxes, scores, labels, ow, oh


def wbf3_per_image(d_n, e_n, r_n, ow, oh):
    b_d, s_d, l_d = d_n[:3]
    b_e, s_e, l_e = e_n[:3]
    b_r, s_r, l_r = r_n[:3]
    per_model_w = WBF_WEIGHTS
    fused_b, fused_s, fused_l = [], [], []
    for cls_id in range(34):
        bl, sl, wl = [], [], []
        for b_src, s_src, l_src, w in [(b_d, s_d, l_d, per_model_w[0]),
                                       (b_e, s_e, l_e, per_model_w[1]),
                                       (b_r, s_r, l_r, per_model_w[2])]:
            m = l_src == cls_id
            if m.any():
                ba = b_src[m].copy()
                sa = s_src[m]
                if len(ba) > 0:
                    areas = (ba[:, 2] - ba[:, 0]) * (ba[:, 3] - ba[:, 1])
                    valid = areas > 1e-6
                    ba, sa = ba[valid], sa[valid]
                if len(ba) > 0:
                    # Normalize to [0, 1] for WBF
                    ba_n = ba.copy()
                    ba_n[:, [0, 2]] /= ow
                    ba_n[:, [1, 3]] /= oh
                    ba_n = np.clip(ba_n, 0.0, 1.0)
                    bl.append(ba_n.tolist())
                    sl.append(sa.tolist())
                    wl.append(w)
        if not bl:
            continue
        assert len(bl) == len(sl) == len(wl), f"cls={cls_id}: bl/sl/wl length mismatch"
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
            # Denormalize back to pixel coords
            fb[:, [0, 2]] *= ow; fb[:, [1, 3]] *= oh
            fused_b.append(fb)
            fused_s.append(fs)
            fused_l.append(np.full(len(fb), cls_id, dtype=np.int64))
    if not fused_b:
        return np.empty((0, 4)), np.empty(0), np.empty(0, dtype=np.int64)
    return np.vstack(fused_b), np.concatenate(fused_s), np.concatenate(fused_l)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--limit", type=int, default=0, help="Test only first N images (0=all)")
    args = p.parse_args()

    # Test set image list
    img_paths = sorted(TEST_DIR.glob("*.jpg"))
    print(f"[T2] Found {len(img_paths)} test images in {TEST_DIR}", flush=True)
    if args.limit > 0:
        img_paths = img_paths[:args.limit]
        print(f"[T2] Test mode: limit to {len(img_paths)} imgs", flush=True)

    # Load 3 models
    print("[T2] Loading D-FINE ...", flush=True)
    t0 = time.time()
    dfine_model, dfine_post = load_dfine()
    print(f"  loaded in {time.time()-t0:.1f}s", flush=True)

    print("[T2] Loading ECDet ...", flush=True)
    t0 = time.time()
    ecdet_model, ecdet_post = load_ecdet()
    print(f"  loaded in {time.time()-t0:.1f}s", flush=True)

    print("[T2] Loading RF-DETR-L ...", flush=True)
    t0 = time.time()
    rfdetr_model = load_rfdetr()
    print(f"  loaded in {time.time()-t0:.1f}s", flush=True)

    # 3 raw preds caches (per-image)
    dfine_preds, ecdet_preds, rfdetr_preds, fused_preds = [], [], [], []

    print(f"\n[T2] Running 3-model inference on {len(img_paths)} imgs ...", flush=True)
    t_start = time.time()
    for idx, img_path in enumerate(img_paths, 1):
        t_img = time.time()
        # 3-model inference
        b_d, s_d, l_d, ow_d, oh_d = infer_dfine(dfine_model, dfine_post, img_path)
        b_e, s_e, l_e, ow_e, oh_e = infer_ecdet(ecdet_model, ecdet_post, img_path)
        b_r, s_r, l_r, ow_r, oh_r = infer_rfdetr(rfdetr_model, img_path)
        ow, oh = ow_d, oh_d  # all should be same
        # Per-model NMS
        b_d, s_d, l_d = class_aware_nms(b_d, s_d, l_d, NMS_IOU)
        b_e, s_e, l_e = class_aware_nms(b_e, s_e, l_e, NMS_IOU)
        b_r, s_r, l_r = class_aware_nms(b_r, s_r, l_r, NMS_IOU)
        # 3-source WBF 2:2:1
        fb, fs, fl = wbf3_per_image((b_d, s_d, l_d), (b_e, s_e, l_e), (b_r, s_r, l_r), ow, oh)
        # Store raw preds (per-image JSON-ready)
        dfine_preds.append({
            "image_filename": img_path.name,
            "boxes": b_d.tolist(), "scores": s_d.tolist(), "labels": l_d.tolist(),
            "ow": ow, "oh": oh,
        })
        ecdet_preds.append({
            "image_filename": img_path.name,
            "boxes": b_e.tolist(), "scores": s_e.tolist(), "labels": l_e.tolist(),
            "ow": ow, "oh": oh,
        })
        rfdetr_preds.append({
            "image_filename": img_path.name,
            "boxes": b_r.tolist(), "scores": s_r.tolist(), "labels": l_r.tolist(),
            "ow": ow, "oh": oh,
        })
        fused_preds.append({
            "image_filename": img_path.name,
            "boxes": fb.tolist(), "scores": fs.tolist(), "labels": fl.tolist(),
            "ow": ow, "oh": oh,
        })
        if idx % 100 == 0 or idx == len(img_paths):
            elapsed = time.time() - t_start
            ips = (idx) / max(elapsed, 0.01)
            print(f"  [{idx}/{len(img_paths)}] {elapsed:.1f}s, {ips:.2f} img/s", flush=True)

    def _collapse_check(name, preds):
        labs = [p["labels"] for p in preds if p["labels"]]
        if not labs:
            raise RuntimeError(f"[T2] {name}: empty labels; refuse save")
        all_l = np.concatenate([np.asarray(x, dtype=np.int64) for x in labs])
        uniq, counts = np.unique(all_l, return_counts=True)
        share = float(counts.max() / len(all_l))
        n_cls = int(len(uniq))
        top = int(uniq[int(np.argmax(counts))])
        scores = np.concatenate([np.asarray(p["scores"], dtype=np.float32) for p in preds if p["scores"]])
        n_unique_scores = int(len(np.unique(np.round(scores, 6)))) if scores.size else 0
        print(
            f"[T2] {name}: n={len(all_l)} n_cls={n_cls} top={top} share={share:.3f} "
            f"unique_scores={n_unique_scores}",
            flush=True,
        )
        min_cls = 1 if args.limit > 0 else 8
        if n_cls < min_cls or share > 0.50:
            raise RuntimeError(
                f"[T2] {name}: collapsed labels n_cls={n_cls} top_share={share:.3f} top={top}. "
                "Refuse writing pseudo_label_raw / submission (this is the C3 0.6049 bug)."
            )
        if n_unique_scores <= 1:
            raise RuntimeError(
                f"[T2] {name}: all scores identical ({float(scores[0]) if scores.size else 'empty'}). "
                "Refuse save (T2 dfine was 0.03198 everywhere)."
            )

    _collapse_check("dfine", dfine_preds)
    _collapse_check("ecdet", ecdet_preds)
    _collapse_check("rfdetr", rfdetr_preds)
    _collapse_check("fused", fused_preds)

    # Save raw preds (Phase 5 source)
    print(f"\n[T2] Saving raw preds to {PSEUDO_DIR} ...", flush=True)
    with open(PSEUDO_DIR / "dfine_preds.json", "w") as f:
        json.dump(dfine_preds, f)
    with open(PSEUDO_DIR / "ecdet_preds.json", "w") as f:
        json.dump(ecdet_preds, f)
    with open(PSEUDO_DIR / "rfdetr_preds.json", "w") as f:
        json.dump(rfdetr_preds, f)
    with open(PSEUDO_DIR / "fused_wbf_2-2-1_preds.json", "w") as f:
        json.dump(fused_preds, f)
    print(f"  dfine_preds.json ({(os.path.getsize(PSEUDO_DIR / 'dfine_preds.json')/1e6):.1f} MB)", flush=True)
    print(f"  ecdet_preds.json ({(os.path.getsize(PSEUDO_DIR / 'ecdet_preds.json')/1e6):.1f} MB)", flush=True)
    print(f"  rfdetr_preds.json ({(os.path.getsize(PSEUDO_DIR / 'rfdetr_preds.json')/1e6):.1f} MB)", flush=True)
    print(f"  fused_wbf_2-2-1_preds.json ({(os.path.getsize(PSEUDO_DIR / 'fused_wbf_2-2-1_preds.json')/1e6):.1f} MB)", flush=True)

    # Summary stats
    total_d = sum(len(p["boxes"]) for p in dfine_preds)
    total_e = sum(len(p["boxes"]) for p in ecdet_preds)
    total_r = sum(len(p["boxes"]) for p in rfdetr_preds)
    total_f = sum(len(p["boxes"]) for p in fused_preds)
    summary = {
        "n_images": len(img_paths),
        "n_boxes": {
            "dfine": total_d,
            "ecdet": total_e,
            "rfdetr": total_r,
            "fused_3src_wbf_2-2-1": total_f,
        },
        "n_images_with_preds": {
            "dfine": sum(1 for p in dfine_preds if p["boxes"]),
            "ecdet": sum(1 for p in ecdet_preds if p["boxes"]),
            "rfdetr": sum(1 for p in rfdetr_preds if p["boxes"]),
            "fused_3src_wbf_2-2-1": sum(1 for p in fused_preds if p["boxes"]),
        },
        "wbf_weights": WBF_WEIGHTS,
        "wbf_iou_thr": WBF_IOU_THR,
        "wbf_conf_type": WBF_CONF_TYPE,
        "nms_iou_pre": NMS_IOU,
        "conf_floor": CONF_FLOOR,
        "max_per_img": MAX_DETS_PER_IMG,
    }
    with open(OUTPUT_DIR / "t2_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n[T2] saved: {OUTPUT_DIR / 't2_summary.json'}", flush=True)
    print(f"[T2] total boxes: dfine={total_d}  ecdet={total_e}  rfdetr={total_r}  fused={total_f}", flush=True)
    print(f"[T2] Total time: {time.time()-t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
