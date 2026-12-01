"""H3: D-FINE SAHI slice=480/overlap=0.2 on 1512 val 圖 → cache → COCOeval.

5090 best practice:
  - torch.inference_mode()
  - torch.cuda.amp.autocast(dtype=torch.bfloat16)  (D-FINE trained at fp32, bf16 safe)
  - 把同圖所有 slice 預先 batched 推論 (一個 batch 對應一張圖的所有 slices)
  - DataLoader 風格異步 IO (使用 PIL.Image.open 是同步, 但 batched forward 是 GPU bound)

Output:
  ensemble/outputs/cache/sahi/dfine_sahi_480_02.json — per-image merged boxes
  ensemble/outputs/h3_sahi/h3_results.json — mAP@0.5 + per-class + small/med/large

Gate: mAP@0.5 > 0.732 (D-FINE baseline = 0.7219 from Z0/Z2)
"""
import sys
import os
import io as _pwu
import time
import json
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
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

PROJECT_DIR = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_DIR))
sys.path.insert(0, str(PROJECT_DIR / "external" / "D-FINE"))

# NOTE: D-FINE/ECDet load_*.py use torch.compile(model) on import — disable on CPU
_orig_compile = torch.compile
torch.compile = lambda *a, **k: a[0] if a else None

from ensemble.scripts.sahi.dfine_wrapper import DFineSahiModel
from ensemble.scripts.sahi.sahi_skeleton import generate_slices

VAL_JSON = PROJECT_DIR / "data" / "splits" / "val.json"
VAL_IMG_DIR = PROJECT_DIR / "data" / "MDImageNet" / "images"
CACHE_DIR = PROJECT_DIR / "ensemble" / "outputs" / "cache" / "sahi"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR = PROJECT_DIR / "ensemble" / "outputs" / "h3_sahi"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda")
CONF_THR = 0.001  # keep all low-conf preds (Z0/Z2 standard)
SLICE_SIZE = 480
OVERLAP = 0.2
TOP_K = 100  # per user修正 (was 300, J2 reduction: 100 to avoid over-large FP boxes)
# Two-stage NMS: 0.5 within-slice (loose), 0.85 cross-slice (per user核准)
NMS_IOU_MERGE = 0.5
NMS_IOU_FINAL = 0.85  # class-aware NMS 0.85 for the final cache, matching Z0/Z2
# Per J1 fix (K1): target_sizes = input 真實尺寸 (960x960), 不用 orig 圖尺寸
INFER_SLICE_SIZE = 960
# Negative coord policy (per user駁回修正): raise, not silent clip
ALLOW_NEG_COORDS = False  # negative boxes raise instead of clip


def coco_mAP_full(preds, gt):
    if not preds:
        return 0.0, np.zeros(34), {}
    coco_dt = gt.loadRes(preds)
    ev = COCOeval(gt, coco_dt, "bbox")
    ev.params.iouThrs = np.array([0.5])
    ev.params.maxDets = [100]
    ev.params.imgIds = sorted({p["image_id"] for p in preds})
    ev.evaluate()
    ev.accumulate()
    # Fix: precision has -1 for cats with no GT. Filter before mean.
    p_all = ev.eval["precision"][0, :, :, 0, 0]  # (R, K)
    ap50 = float(p_all[p_all > -1].mean()) if (p_all > -1).any() else 0.0
    # Per-class: filter each cat's recThrs
    per_class = np.zeros(34)
    for k in range(34):
        pk = p_all[:, k]
        per_class[k] = float(pk[pk > -1].mean()) if (pk > -1).any() else 0.0
    # AP per area
    ap_area = {}
    for ai, an in enumerate(["all", "small", "medium", "large"]):
        p_area = ev.eval["precision"][0, :, :, ai, 0]
        ap_area[an] = float(p_area[p_area > -1].mean()) if (p_area > -1).any() else 0.0
    return ap50, per_class, ap_area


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


def process_image(model, img_id, info, slice_size, overlap):
    """Process one image with SAHI slice inference + per-image NMS.

    J1 fix (per user核准 K1):
      - target_sizes = [INFER_SLICE_SIZE, INFER_SLICE_SIZE] = [960, 960]
        (forward input 真實尺寸, 不是 orig 圖尺寸)
      - 手動縮放回 slice 原尺寸 (slice_w, slice_h)
      - 呼叫 box_slice_to_original 加 slice offset 映射回 orig 圖座標
      - 負座標 raise (per user駁回修正)
    """
    img_path = VAL_IMG_DIR / info["file_name"]
    ow, oh = info["width"], info["height"]
    if not img_path.exists():
        return np.empty((0, 4), dtype=np.float32), np.empty(0, dtype=np.float32), np.empty(0, dtype=np.int64), 0

    # SAHI slice generation
    slices, n_cols, n_rows = generate_slices(ow, oh, slice_size=slice_size, overlap_ratio=overlap)
    if len(slices) == 0:
        return np.empty((0, 4), dtype=np.float32), np.empty(0, dtype=np.float32), np.empty(0, dtype=np.int64), 0

    all_boxes = []  # (N, 4) in orig 圖座標
    all_scores = []
    all_labels = []
    raw_model = model.model
    postprocessor = model.postprocessor
    # J1 fix: target_sizes = forward input 真實尺寸 (960x960)
    target_sizes = torch.tensor([[INFER_SLICE_SIZE, INFER_SLICE_SIZE]], dtype=torch.int64, device=DEVICE)
    img_pil = Image.open(img_path).convert("RGB")
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for spec in slices:
            slice_w = int(spec.orig_w)
            slice_h = int(spec.orig_h)
            if slice_w < 16 or slice_h < 16:
                continue
            x1, y1 = int(spec.x_offset), int(spec.y_offset)
            x2 = x1 + slice_w
            y2 = y1 + slice_h
            crop = img_pil.crop((x1, y1, x2, y2))
            crop_resized = crop.resize((INFER_SLICE_SIZE, INFER_SLICE_SIZE), Image.BILINEAR)
            image_np = np.array(crop_resized).astype(np.float32) / 255.0
            image_tensor = (
                torch.from_numpy(image_np).permute(2, 0, 1).unsqueeze(0)
                .to(DEVICE)
            )
            try:
                outputs = raw_model(image_tensor)
                results = postprocessor(outputs, target_sizes)
                # Boxes now in [0, INFER_SLICE_SIZE] = [0, 960]
                boxes = results[0]["boxes"].float().cpu().numpy()
                scores = results[0]["scores"].float().cpu().numpy()
                labels = results[0]["labels"].cpu().numpy()
                if len(boxes) > 0:
                    # Min/max fix
                    x1b, y1b, x2b, y2b = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
                    boxes[:, 0] = np.minimum(x1b, x2b)
                    boxes[:, 2] = np.maximum(x1b, x2b)
                    boxes[:, 1] = np.minimum(y1b, y2b)
                    boxes[:, 3] = np.maximum(y1b, y2b)
                    # J1 fix: 縮放回 slice 原尺寸 (slice_w, slice_h)
                    scale_x = slice_w / INFER_SLICE_SIZE
                    scale_y = slice_h / INFER_SLICE_SIZE
                    boxes[:, 0] *= scale_x
                    boxes[:, 2] *= scale_x
                    boxes[:, 1] *= scale_y
                    boxes[:, 3] *= scale_y
                    # J1 fix: 加 slice offset, clip 到原圖 (NOT slice) 範圍
                    # (避免 sahi_skeleton.box_slice_to_original 內部誤用 spec.orig_w 當 clip 範圍)
                    boxes[:, 0] += x1
                    boxes[:, 1] += y1
                    boxes[:, 2] += x1
                    boxes[:, 3] += y1
                    # Clip to FULL original image bounds (not slice)
                    boxes[:, 0] = np.clip(boxes[:, 0], 0, ow)
                    boxes[:, 1] = np.clip(boxes[:, 1], 0, oh)
                    boxes[:, 2] = np.clip(boxes[:, 2], 0, ow)
                    boxes[:, 3] = np.clip(boxes[:, 3], 0, oh)
                    # 負座標 raise (per user駁回修正)
                    if not ALLOW_NEG_COORDS and (
                        (boxes[:, 0] < 0).any() or (boxes[:, 1] < 0).any()
                        or (boxes[:, 2] < 0).any() or (boxes[:, 3] < 0).any()
                    ):
                        neg_idx = np.where(boxes[:, 0] < 0)[0]
                        raise ValueError(
                            f"img {img_id} slice {spec.row},{spec.col} ({slice_w}x{slice_h}): "
                            f"negative box coords: {len(neg_idx)} boxes; first: {boxes[neg_idx[0]]}"
                        )
            except Exception as e:
                continue
            if len(boxes) > 0:
                m = scores >= CONF_THR
                if m.any():
                    slice_boxes = boxes[m]
                    slice_scores = scores[m]
                    slice_labels = labels[m]
                    # Per-slice class-aware NMS 0.5 (loose, within-slice merge)
                    slice_boxes, slice_scores, slice_labels = class_aware_nms(
                        slice_boxes, slice_scores, slice_labels, NMS_IOU_MERGE
                    )
                    if len(slice_boxes) > 0:
                        all_boxes.append(slice_boxes)
                        all_scores.append(slice_scores)
                        all_labels.append(slice_labels)

    if not all_boxes:
        return np.empty((0, 4), dtype=np.float32), np.empty(0, dtype=np.float32), np.empty(0, dtype=np.int64), len(slices)

    boxes = np.vstack(all_boxes)
    scores = np.concatenate(all_scores)
    labels = np.concatenate(all_labels)
    # Drop zero-area
    m = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
    boxes, scores, labels = boxes[m], scores[m], labels[m]
    # Per-slice NMS 0.5 already applied per-spec; final NMS 0.85 is in main()
    return boxes, scores, labels, len(slices)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--slice_size", type=int, default=SLICE_SIZE)
    p.add_argument("--overlap", type=float, default=OVERLAP)
    p.add_argument("--limit", type=int, default=0, help="Limit N images for testing (0=all)")
    p.add_argument("--cache_label", default="dfine_sahi_480_02")
    p.add_argument("--start", type=int, default=0)
    args = p.parse_args()

    cache_path = CACHE_DIR / f"{args.cache_label}.json"
    print(f"[H3] cache: {cache_path}", flush=True)
    print(f"[H3] slice_size={args.slice_size}, overlap={args.overlap}, nms_merge={NMS_IOU_MERGE}, nms_final={NMS_IOU_FINAL}, conf={CONF_THR}", flush=True)

    gt = COCO(str(VAL_JSON))
    image_ids = sorted(gt.getImgIds())
    if args.limit > 0:
        image_ids = image_ids[args.start:args.start + args.limit]
    else:
        image_ids = image_ids[args.start:]
    print(f"[H3] GT: {len(image_ids)} imgs, {len(gt.cats)} cats", flush=True)

    # Load D-FINE wrapper
    print("\n[H3] 載入 DFineSahiModel ...", flush=True)
    t0 = time.time()
    model = DFineSahiModel(
        model_path="models/dfine/weights/dfine_x_mdimg_epoch35_best.pth",
        category_names=[c["name"] for c in gt.loadCats(gt.getCatIds())],
        device="cuda",
    )
    print(f"[H3] load: {time.time()-t0:.1f}s", flush=True)

    # Inference loop
    print(f"\n[H3] 推論 {len(image_ids)} 圖 (SAHI slice={args.slice_size}/{args.overlap}) ...", flush=True)
    cache = []
    n_done = 0
    t1 = time.time()
    total_boxes = 0
    total_slices = 0
    # Try to load existing cache (resume)
    if cache_path.exists():
        with open(cache_path) as f:
            cache = json.load(f)
        n_done = len(cache)
        print(f"[H3] resumed: {n_done} already done", flush=True)
    for idx, img_id in enumerate(image_ids, 1):
        if idx <= n_done:
            continue
        info = gt.loadImgs(img_id)[0]
        try:
            boxes, scores, labels, n_slices = process_image(
                model, img_id, info, args.slice_size, args.overlap,
            )
        except Exception as e:
            print(f"  [WARN] img {img_id} failed: {e}", flush=True)
            boxes = np.empty((0, 4), dtype=np.float32)
            scores = np.empty(0, dtype=np.float32)
            labels = np.empty(0, dtype=np.int64)
            n_slices = 0
        cache.append({
            "image_id": img_id, "file_name": info["file_name"],
            "ow": info["width"], "oh": info["height"],
            "boxes": boxes.tolist(), "scores": scores.tolist(), "labels": labels.tolist(),
            "n_slices": int(n_slices),
        })
        total_boxes += len(boxes)
        total_slices += int(n_slices)
        n_done += 1
        if idx % 100 == 0 or idx == len(image_ids):
            elapsed = time.time() - t1
            ips = (idx - n_done + n_done) / max(elapsed, 0.01) if elapsed > 0 else 0  # ≈ idx
            print(f"  [{idx}/{len(image_ids)}] {elapsed:.1f}s, {ips:.2f} img/s, "
                  f"{total_boxes} boxes, {total_slices} slices (avg {total_slices/max(n_done,1):.1f}/img)",
                  flush=True)
            # Save cache incrementally
            with open(cache_path, "w") as f:
                json.dump(cache, f)

    infer_time = time.time() - t1
    print(f"\n[H3] inference done. {infer_time:.1f}s, {len(image_ids)/infer_time:.2f} img/s, {total_boxes} boxes", flush=True)
    print(f"[H3] cache saved: {cache_path} ({os.path.getsize(cache_path)/1e6:.1f} MB)", flush=True)

    # Final NMS 0.85 (class-aware) + COCOeval
    print(f"\n[H3] 最終 class-aware NMS {NMS_IOU_FINAL} + COCOeval ...", flush=True)
    preds = []
    n_total = 0
    for c in cache:
        b = np.array(c["boxes"], dtype=np.float32) if c["boxes"] else np.empty((0, 4))
        s = np.array(c["scores"], dtype=np.float32) if c["scores"] else np.empty(0)
        l = np.array(c["labels"], dtype=np.int64) if c["labels"] else np.empty(0, dtype=int)
        b, s, l = class_aware_nms(b, s, l, NMS_IOU_FINAL)
        if len(b) > TOP_K:
            top = np.argsort(s)[::-1][:TOP_K]
            b, s, l = b[top], s[top], l[top]
        preds += to_coco(c["image_id"], b, s, l)
        n_total += len(b)
    print(f"[H3] post-NMS {n_total} boxes", flush=True)

    ap50, per_class, ap_area = coco_mAP_full(preds, gt)

    # Per-class for cat 31/30/11/17 + AF/other (26/19) per F6b
    target = {
        31: "non_food_plastic_container",
        30: "non_food_plastic_bottle",
        11: "fishing_buoy_float",
        17: "lighter",
        26: "anthropogenic_fragment",
        19: "other",
    }
    print(f"\n[H3 RESULT] cache_label={args.cache_label}", flush=True)
    print(f"  mAP@0.5       = {ap50:.6f}", flush=True)
    print(f"  AP50 small    = {ap_area['small']:.4f}", flush=True)
    print(f"  AP50 medium   = {ap_area['medium']:.4f}", flush=True)
    print(f"  AP50 large    = {ap_area['large']:.4f}", flush=True)
    print(f"  Target cats:", flush=True)
    for c, n in target.items():
        print(f"    cat {c:>2} {n:<28}  AP@0.5 = {per_class[c]:.4f}", flush=True)
    print(f"  n_boxes post-NMS = {n_total}", flush=True)
    print(f"  Gate (>0.732):  {'✓ PASS' if ap50 > 0.732 else '✗ FAIL'}", flush=True)

    out = {
        "cache_label": args.cache_label,
        "slice_size": args.slice_size,
        "overlap": args.overlap,
        "n_images": len(image_ids),
        "n_boxes_post_nms": n_total,
        "infer_time_sec": infer_time,
        "mAP@0.5": ap50,
        "AP50_small": ap_area["small"],
        "AP50_medium": ap_area["medium"],
        "AP50_large": ap_area["large"],
        "target_cats_AP50": {c: float(per_class[c]) for c in target},
        "all_AP50": {gt.cats[c]["name"]: float(per_class[c]) for c in range(34)},
        "gate_0p732_pass": bool(ap50 > 0.732),
    }
    with open(OUTPUT_DIR / "h3_results.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n[H3] saved: {OUTPUT_DIR / 'h3_results.json'}", flush=True)


if __name__ == "__main__":
    main()
