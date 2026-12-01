#!/usr/bin/env python3
"""DEAD experiment: stretch-trained D-FINE + center-pad letterbox infer (fill=114).

Measured −0.011 vs stretch. Do NOT use this for T3.
T3 train/eval geometry is bottom-right PadToSize fill=0:
  ensemble/scripts/wbf_sweeps/eval_letterbox_dfine.py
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

PROJECT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT / "ensemble" / "scripts" / "wbf_sweeps"))
import optimized_inference as inf  # noqa: E402
from night_push_combo import AF, eval_map, fuse_val, load_val, nms  # noqa: E402

OUT = PROJECT / "ensemble" / "outputs" / "night_push"
OUT.mkdir(parents=True, exist_ok=True)
VAL_JSON = PROJECT / "data" / "splits" / "val.json"
VAL_DIR = PROJECT / "data" / "splits" / "images" / "val"
SIZE = 960
BATCH = 8
FILL = (114, 114, 114)


def letterbox(img: Image.Image, size=SIZE, fill=FILL):
    ow, oh = img.size
    scale = min(size / ow, size / oh)
    nw, nh = int(round(ow * scale)), int(round(oh * scale))
    resized = img.resize((nw, nh), Image.BILINEAR)
    canvas = Image.new("RGB", (size, size), fill)
    pad_x = (size - nw) // 2
    pad_y = (size - nh) // 2
    canvas.paste(resized, (pad_x, pad_y))
    return canvas, ow, oh, scale, pad_x, pad_y


def unletterbox_xyxy(boxes, ow, oh, scale, pad_x, pad_y):
    """boxes in 960-canvas xyxy -> original image xyxy."""
    if len(boxes) == 0:
        return boxes
    b = boxes.astype(np.float32).copy()
    b[:, [0, 2]] = (b[:, [0, 2]] - pad_x) / scale
    b[:, [1, 3]] = (b[:, [1, 3]] - pad_y) / scale
    b[:, [0, 2]] = np.clip(b[:, [0, 2]], 0, ow)
    b[:, [1, 3]] = np.clip(b[:, [1, 3]], 0, oh)
    return b


def main():
    inf.INFER_SIZE = SIZE
    t0 = time.time()
    coco = COCO(str(VAL_JSON))
    iids = sorted(coco.getImgIds())
    print("[lb] loading D-FINE 960 letterbox", flush=True)
    model, post = inf.load_dfine(compile_model=True)

    cache = []
    n = len(iids)
    for i in range(0, n, BATCH):
        batch_ids = iids[i : i + BATCH]
        pil_imgs, metas = [], []
        for iid in batch_ids:
            im = coco.loadImgs(iid)[0]
            p = VAL_DIR / im["file_name"]
            img = Image.open(p).convert("RGB")
            canvas, ow, oh, scale, px, py = letterbox(img)
            img.close()
            pil_imgs.append(canvas)
            metas.append((ow, oh, scale, px, py, iid, im["file_name"]))
        # tell postprocessor the canvas size so boxes come back in 960 space
        orig_whs = [(SIZE, SIZE)] * len(pil_imgs)
        results = inf.dfine_batch_infer(model, post, pil_imgs, orig_whs)
        for (ow, oh, scale, px, py, iid, fn), (b, s, l) in zip(metas, results):
            b = unletterbox_xyxy(b, ow, oh, scale, px, py)
            cache.append(
                {
                    "image_id": int(iid),
                    "file_name": fn,
                    "ow": int(ow),
                    "oh": int(oh),
                    "boxes": b.tolist() if len(b) else [],
                    "scores": s.tolist() if len(s) else [],
                    "labels": l.tolist() if len(l) else [],
                }
            )
        done = min(i + BATCH, n)
        if done % 80 == 0 or done == n:
            print(f"[lb] {done}/{n} {time.time()-t0:.1f}s", flush=True)

    path = OUT / "dfine_cache_letterbox960.json"
    json.dump(cache, open(path, "w"))
    print(f"[lb] wrote {path}", flush=True)

    d960, e960, r960 = load_val()
    dlb = []
    for c in cache:
        b = np.array(c["boxes"], np.float32) if c["boxes"] else np.empty((0, 4), np.float32)
        s = np.array(c["scores"], np.float32) if c["scores"] else np.empty(0, np.float32)
        l = np.array(c["labels"], np.int64) if c["labels"] else np.empty(0, np.int64)
        b, s, l = nms(b, s, l)
        dlb.append((int(c["image_id"]), int(c["ow"]), int(c["oh"]), b, s, l, c["file_name"]))
    assert [x[0] for x in dlb] == [x[0] for x in d960]

    recs = []

    def run(name, d_use, skip, scale, dets):
        preds, nbox = fuse_val(d_use, e960, r960, skip, scale, dets)
        m = eval_map(preds, coco)
        rec = {"name": name, "mAP50": m, "n_box": nbox}
        recs.append(rec)
        print(f"[lb] {name:40s} mAP={m:.4f} boxes={nbox}", flush=True)
        json.dump({"recs": recs, "elapsed": time.time() - t0}, open(OUT / "letterbox_wbf.json", "w"), indent=2)

    run("D_letterbox+E+R_d100", dlb, 0.001, None, 100)
    run("D_letterbox+E+R_C3", dlb, 0.03, {AF: 0.7}, 300)
    run("D_stretch+E+R_C3_ref", d960, 0.03, {AF: 0.7}, 300)
    print(f"[lb] done {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
