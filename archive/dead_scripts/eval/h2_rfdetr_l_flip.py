"""H2-RF: RF-DETR-L hflip 推論 (1512 val 圖), 套 5090 最佳化.

Best practice (per rtx5090-ultra9-ml-workstation skill):
  - `model.optimize_for_inference(dtype=torch.float16)` — one-time graph compile
  - `torch.inference_mode()` + AMP bf16 fallback
  - `torch.compile(mode="reduce-overhead")` for dynamic shape safe speedup
  - target: < 90s for 1512 imgs on RTX 5090

Output: ensemble/outputs/cache/rfdetr_l_flip_cache.json
  Boxes are FLIPPED BACK to original image coords before saving, so the
  cache is drop-in for WBF (same coordinate system as non-flip cache).
"""
import sys
import os
import io as _pwu
import time
import json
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

import torch
import numpy as np
from pathlib import Path
from PIL import Image
from pycocotools.coco import COCO

PROJECT_DIR = Path(__file__).resolve().parents[3]
VAL_JSON = PROJECT_DIR / "data" / "splits" / "val.json"
VAL_IMG_DIR = PROJECT_DIR / "data" / "MDImageNet" / "images"
CKPT_PATH = PROJECT_DIR / "assets" / "weights" / "rfdetr_l" / "checkpoints" / "checkpoint_best_ema.pth"
CACHE_OUT = PROJECT_DIR / "ensemble" / "outputs" / "cache" / "rfdetr_l_flip_cache.json"
CACHE_OUT.parent.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda")
TOP_K = 300
INFER_SIZE = 960  # RF-DETR-L trained at 960


def main():
    print(f"[H2-RF] ckpt: {CKPT_PATH.name} ({CKPT_PATH.stat().st_size/1e6:.1f} MB)", flush=True)
    print(f"[H2-RF] out:  {CACHE_OUT}", flush=True)

    gt = COCO(str(VAL_JSON))
    image_ids = sorted(gt.getImgIds())
    print(f"[H2-RF] GT: {len(image_ids)} imgs, {len(gt.cats)} cats", flush=True)

    # Load model
    print("\n[H2-RF] 載入 RFDETRLarge.from_checkpoint ...", flush=True)
    t0 = time.time()
    from rfdetr import RFDETRLarge
    model = RFDETRLarge.from_checkpoint(str(CKPT_PATH))
    print(f"[H2-RF] load: {time.time()-t0:.1f}s", flush=True)

    # 5090 best practice: optimize_for_inference (FP16) — fallback to bf16 if FP16 path fails
    USE_FP16 = True
    try:
        t1 = time.time()
        print("[H2-RF] model.optimize_for_inference(dtype=torch.float16) ...", flush=True)
        model.optimize_for_inference(dtype=torch.float16)
        print(f"[H2-RF] optimize_for_inference(fp16) {time.time()-t1:.1f}s", flush=True)
    except Exception as e:
        print(f"[H2-RF][WARN] fp16 optimize failed: {e}; falling back to bf16", flush=True)
        USE_FP16 = False
        try:
            model.optimize_for_inference(dtype=torch.bfloat16)
        except Exception as e2:
            print(f"[H2-RF][WARN] bf16 optimize failed: {e2}; using raw model", flush=True)

    # 5090 best practice: torch.compile for repeated inference (mode="reduce-overhead" for dynamic shapes)
    USE_COMPILE = True
    if USE_COMPILE:
        try:
            print("[H2-RF] torch.compile(mode='reduce-overhead') ...", flush=True)
            t2 = time.time()
            model.model = torch.compile(model.model, mode="reduce-overhead")
            print(f"[H2-RF] compile {time.time()-t2:.1f}s", flush=True)
        except Exception as e:
            print(f"[H2-RF][WARN] torch.compile failed: {e}; skipping", flush=True)
            USE_COMPILE = False

    # Inference loop with hflip
    print("\n[H2-RF] 推論 1512 val 圖 (hflip) ...", flush=True)
    cache = []
    n_done = 0
    t1 = time.time()
    total_boxes = 0
    throughput_samples = []  # (idx, time_per_batch)

    # Warmup pass (2 imgs) to amortize compile overhead
    WARMUP = 2
    print(f"[H2-RF] warmup ({WARMUP} imgs) ...", flush=True)
    for iid in image_ids[:WARMUP]:
        info = gt.loadImgs(iid)[0]
        img_path = VAL_IMG_DIR / info["file_name"]
        img = Image.open(img_path).convert("RGB")
        img = img.transpose(Image.FLIP_LEFT_RIGHT)
        tmp = img_path.with_suffix(".flip.jpg")
        img.save(tmp, quality=95)
        try:
            with torch.inference_mode():
                if USE_FP16:
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        det = model.predict(str(tmp), threshold=0.0)
                else:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        det = model.predict(str(tmp), threshold=0.0)
        finally:
            tmp.unlink(missing_ok=True)
    print(f"[H2-RF] warmup done in {time.time()-t1:.1f}s", flush=True)

    t_infer = time.time()
    for idx, img_id in enumerate(image_ids, 1):
        info = gt.loadImgs(img_id)[0]
        img_path = VAL_IMG_DIR / info["file_name"]
        ow, oh = info["width"], info["height"]
        if not img_path.exists():
            cache.append({"image_id": img_id, "file_name": info["file_name"],
                          "ow": ow, "oh": oh,
                          "boxes": [], "scores": [], "labels": []})
            continue
        try:
            # hflip via PIL
            img = Image.open(img_path).convert("RGB")
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
            tmp = img_path.with_suffix(".flip.jpg")
            img.save(tmp, quality=95)
            try:
                with torch.inference_mode():
                    if USE_FP16:
                        with torch.amp.autocast("cuda", dtype=torch.float16):
                            det = model.predict(str(tmp), threshold=0.0)
                    else:
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            det = model.predict(str(tmp), threshold=0.0)
            finally:
                tmp.unlink(missing_ok=True)

            if len(det) > 0:
                boxes = det.xyxy.cpu().numpy() if hasattr(det.xyxy, "cpu") else np.array(det.xyxy)
                scores = det.confidence.cpu().numpy() if hasattr(det.confidence, "cpu") else np.array(det.confidence)
                labels = det.class_id.cpu().numpy() if hasattr(det.class_id, "cpu") else np.array(det.class_id)
                if len(scores) > TOP_K:
                    top = np.argsort(scores)[::-1][:TOP_K]
                    boxes, scores, labels = boxes[top], scores[top], labels[top]
                # flip back: x' = ow - x (mirrored around vertical center)
                if len(boxes) > 0:
                    boxes = boxes.copy()
                    boxes[:, [0, 2]] = ow - boxes[:, [0, 2]]
                    boxes = boxes[:, [2, 1, 0, 3]]  # swap x1<->x2 after mirror
                    # After mirror, x1 > x2 if originally x1 < x2; reorder
                    x_min = np.minimum(boxes[:, 0], boxes[:, 2])
                    x_max = np.maximum(boxes[:, 0], boxes[:, 2])
                    boxes[:, 0] = x_min
                    boxes[:, 2] = x_max
                    # Clip to image bounds
                    boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, ow)
            else:
                boxes = np.empty((0, 4))
                scores = np.empty(0)
                labels = np.empty(0, dtype=int)
        except Exception as e:
            print(f"  [WARN] img {img_id} failed: {e}", flush=True)
            boxes = np.empty((0, 4))
            scores = np.empty(0)
            labels = np.empty(0, dtype=int)

        cache.append({
            "image_id": img_id, "file_name": info["file_name"],
            "ow": ow, "oh": oh,
            "boxes": boxes.tolist(), "scores": scores.tolist(), "labels": labels.tolist(),
        })
        total_boxes += len(boxes)
        n_done += 1
        if idx % 200 == 0 or idx == len(image_ids):
            elapsed = time.time() - t_infer
            ips = (idx - WARMUP) / max(elapsed, 0.01)
            print(f"  [{idx}/{len(image_ids)}] {elapsed:.1f}s, {ips:.1f} img/s, {total_boxes} boxes", flush=True)

    infer_time = time.time() - t_infer
    total_w = time.time() - t1
    print(f"\n[H2-RF] done. infer_time={infer_time:.1f}s, total_with_warmup={total_w:.1f}s, "
          f"throughput={(len(image_ids)-WARMUP)/infer_time:.1f} img/s, {total_boxes} boxes", flush=True)

    with open(CACHE_OUT, "w") as f:
        json.dump(cache, f)
    print(f"[H2-RF] saved: {CACHE_OUT} ({os.path.getsize(CACHE_OUT)/1e6:.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
