#!/usr/bin/env python3
"""LIVE-style val infer for letterbox D-FINE (MUST match train PadToSize).

Train uses ResizeMaxEdge(960) then PadToSize bottom-right fill=0.
This script does the same, then unpads xyxy.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "ensemble" / "scripts"))
import optimized_inference as inf  # noqa: E402

OUT = PROJECT / "ensemble" / "outputs" / "letterbox_eval"
OUT.mkdir(parents=True, exist_ok=True)
VAL_JSON = PROJECT / "data" / "splits" / "val.json"
VAL_DIR = PROJECT / "data" / "splits" / "images" / "val"
SIZE = 960
FILL = 0
BATCH = 8


def letterbox_br(img: Image.Image, size=SIZE, fill=FILL):
    """Shorter-edge / long-edge cap 960, pad bottom-right. Matches PadToSize."""
    ow, oh = img.size
    scale = min(size / ow, size / oh)
    nw, nh = int(round(ow * scale)), int(round(oh * scale))
    nw, nh = min(nw, size), min(nh, size)
    resized = img.resize((nw, nh), Image.BILINEAR)
    canvas = Image.new("RGB", (size, size), (fill, fill, fill))
    canvas.paste(resized, (0, 0))  # top-left content, pad right+bottom
    pad_x, pad_y = 0, 0
    return canvas, ow, oh, scale, pad_x, pad_y, nw, nh


def unpad_xyxy(boxes, ow, oh, scale):
    if len(boxes) == 0:
        return boxes
    b = boxes.astype(np.float32).copy()
    b /= scale
    b[:, [0, 2]] = np.clip(b[:, [0, 2]], 0, ow)
    b[:, [1, 3]] = np.clip(b[:, [1, 3]], 0, oh)
    return b


def coco_map(preds, gt):
    if not preds:
        return 0.0
    dt = gt.loadRes(preds)
    ev = COCOeval(gt, dt, "bbox")
    ev.params.iouThrs = np.array([0.5])
    ev.params.maxDets = [100]
    ev.params.catIds = list(range(34))
    ev.params.imgIds = sorted({p["image_id"] for p in preds})
    ev.evaluate()
    ev.accumulate()
    prec = ev.eval["precision"][0, :, :, 0, 0]
    per = []
    for k in range(prec.shape[1]):
        valid = prec[:, k]
        valid = valid[valid > -1]
        per.append(float(valid.mean()) if valid.size else np.nan)
    return float(np.nanmean(np.asarray(per, dtype=np.float64)))


def main():
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--tag", default="letterbox")
    args = p.parse_args()

    inf.INFER_SIZE = SIZE
    inf.DFINE_WEIGHTS = Path(args.ckpt)
    t0 = time.time()
    coco = COCO(str(VAL_JSON))
    iids = sorted(coco.getImgIds())
    print(f"[lb-eval] ckpt={args.ckpt}", flush=True)
    model, post = inf.load_dfine(compile_model=True)

    preds = []
    n = len(iids)
    for i in range(0, n, BATCH):
        batch_ids = iids[i : i + BATCH]
        pil_imgs, metas = [], []
        for iid in batch_ids:
            im = coco.loadImgs(iid)[0]
            img = Image.open(VAL_DIR / im["file_name"]).convert("RGB")
            canvas, ow, oh, scale, px, py, nw, nh = letterbox_br(img)
            img.close()
            pil_imgs.append(canvas)
            metas.append((ow, oh, scale, iid))
        results = inf.dfine_batch_infer(model, post, pil_imgs, [(SIZE, SIZE)] * len(pil_imgs))
        for (ow, oh, scale, iid), (b, s, l) in zip(metas, results):
            b = unpad_xyxy(b, ow, oh, scale)
            if len(l):
                ok = (l >= 0) & (l < 34)
                b, s, l = b[ok], s[ok], l[ok]
            b, s, l = inf.class_aware_nms(b, s, l, inf.NMS_IOU)
            if len(s) > 100:
                top = np.argsort(-s)[:100]
                b, s, l = b[top], s[top], l[top]
            for box, sc, lab in zip(b, s, l):
                x1, y1, x2, y2 = map(float, box)
                w, h = max(0.0, x2 - x1), max(0.0, y2 - y1)
                if w <= 0 or h <= 0:
                    continue
                preds.append(
                    {
                        "image_id": int(iid),
                        "category_id": int(lab),
                        "bbox": [x1, y1, w, h],
                        "score": float(sc),
                    }
                )
        done = min(i + BATCH, n)
        if done % 80 == 0 or done == n:
            print(f"[lb-eval] {done}/{n} {time.time()-t0:.1f}s", flush=True)

    m = coco_map(preds, coco)
    rec = {"ckpt": args.ckpt, "tag": args.tag, "mAP50": m, "n_pred": len(preds), "elapsed": time.time() - t0}
    out = OUT / f"letterbox_eval_{args.tag}.json"
    json.dump(rec, open(out, "w"), indent=2)
    print(f"[lb-eval] mAP50={m:.4f} n={len(preds)} -> {out}", flush=True)


if __name__ == "__main__":
    main()
