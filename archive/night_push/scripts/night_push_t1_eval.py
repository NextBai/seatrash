#!/usr/bin/env python3
"""LIVE harness eval of T1 D-FINE (best_stg1.pth) fused with cached ECDet+RF."""
from __future__ import annotations

import json
import os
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
T1_CKPT = Path(os.environ.get("SEATRASH_RUNS", str(PROJECT / "runs"))) / "dfine_t1" / "best_stg1.pth"
BATCH = 8


def main():
    inf.INFER_SIZE = 960
    inf.DFINE_WEIGHTS = T1_CKPT
    t0 = time.time()
    coco = COCO(str(VAL_JSON))
    iids = sorted(coco.getImgIds())
    print(f"[t1eval] loading T1 D-FINE {T1_CKPT}", flush=True)
    model, post = inf.load_dfine(compile_model=True)

    cache = []
    n = len(iids)
    for i in range(0, n, BATCH):
        batch_ids = iids[i : i + BATCH]
        pil_imgs, orig_whs, metas = [], [], []
        for iid in batch_ids:
            im = coco.loadImgs(iid)[0]
            p = VAL_DIR / im["file_name"]
            img = Image.open(p).convert("RGB")
            ow, oh = img.size
            resized = img.resize((960, 960), Image.BILINEAR)
            pil_imgs.append(resized)
            orig_whs.append((ow, oh))
            metas.append((ow, oh, iid, im["file_name"]))
            img.close()
        results = inf.dfine_batch_infer(model, post, pil_imgs, orig_whs)
        for (ow, oh, iid, fn), (b, s, l) in zip(metas, results):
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
            print(f"[t1eval] {done}/{n} {time.time()-t0:.1f}s", flush=True)

    json.dump(cache, open(OUT / "dfine_cache_t1.json", "w"))
    print("[t1eval] cache written", flush=True)

    d960, e960, r960 = load_val()
    dt1 = []
    for c in cache:
        b = np.array(c["boxes"], np.float32) if c["boxes"] else np.empty((0, 4), np.float32)
        s = np.array(c["scores"], np.float32) if c["scores"] else np.empty(0, np.float32)
        l = np.array(c["labels"], np.int64) if c["labels"] else np.empty(0, np.int64)
        b, s, l = nms(b, s, l)
        dt1.append((int(c["image_id"]), int(c["ow"]), int(c["oh"]), b, s, l, c["file_name"]))
    assert [x[0] for x in dt1] == [x[0] for x in d960]

    recs = []

    def run(name, d_use, skip, scale, dets):
        preds, nbox = fuse_val(d_use, e960, r960, skip, scale, dets)
        m = eval_map(preds, coco)
        rec = {"name": name, "mAP50": m, "n_box": nbox}
        recs.append(rec)
        print(f"[t1eval] {name:40s} mAP={m:.4f} boxes={nbox}", flush=True)
        json.dump({"recs": recs, "elapsed": time.time() - t0}, open(OUT / "t1_live_eval.json", "w"), indent=2)

    run("T1+E+R_d100", dt1, 0.001, None, 100)
    run("T1+E+R_C3", dt1, 0.03, {AF: 0.7}, 300)
    run("LIVE_D+E+R_C3_ref", d960, 0.03, {AF: 0.7}, 300)
    run("LIVE_D+E+R_d100_ref", d960, 0.001, None, 100)
    print(f"[t1eval] done {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
