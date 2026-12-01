#!/usr/bin/env python3
"""D-FINE-X val inference at 1120 (LIVE ep35 EMA), save cache, WBF vs 960 3-src.

Previous 1120 experiment used failed H4 RF-DETR weights (0.6475). This uses
the actual D-FINE production checkpoint.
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

PROJECT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT / "ensemble" / "scripts" / "wbf_sweeps"))
import optimized_inference as inf  # noqa: E402
from night_push_combo import eval_map, fuse_val, load_val, nms, wbf_one, W, AF  # noqa: E402

OUT = PROJECT / "ensemble" / "outputs" / "night_push"
OUT.mkdir(parents=True, exist_ok=True)
VAL_JSON = PROJECT / "data" / "splits" / "val.json"
VAL_DIR = PROJECT / "data" / "splits" / "images" / "val"
SIZE = 1120
BATCH = 4


def main():
    inf.INFER_SIZE = SIZE
    t0 = time.time()
    coco = COCO(str(VAL_JSON))
    iids = sorted(coco.getImgIds())
    paths, fnames, ows_ohs = [], [], []
    for iid in iids:
        im = coco.loadImgs(iid)[0]
        p = VAL_DIR / im["file_name"]
        paths.append(p)
        fnames.append(im["file_name"])
        img = Image.open(p)
        ows_ohs.append((img.size[0], img.size[1], iid, im["file_name"]))
        img.close()

    print(f"[1120] loading D-FINE eval_spatial_size={SIZE}", flush=True)
    model, post = inf.load_dfine(compile_model=True)
    cache = []
    n = len(paths)
    for i in range(0, n, BATCH):
        batch_paths = paths[i : i + BATCH]
        meta = ows_ohs[i : i + BATCH]
        pil_imgs, orig_whs = [], []
        for p, (ow, oh, iid, fn) in zip(batch_paths, meta):
            img = Image.open(p).convert("RGB")
            resized = img.resize((SIZE, SIZE), Image.BILINEAR)
            pil_imgs.append(resized)
            orig_whs.append((ow, oh))
            img.close()
        results = inf.dfine_batch_infer(model, post, pil_imgs, orig_whs)
        for (ow, oh, iid, fn), (b, s, l) in zip(meta, results):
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
            print(f"[1120] {done}/{n} {time.time()-t0:.1f}s", flush=True)

    cache_path = OUT / "dfine_cache_1120.json"
    json.dump(cache, open(cache_path, "w"))
    print(f"[1120] wrote {cache_path} n={len(cache)} {time.time()-t0:.1f}s", flush=True)

    # Build NMS'd 1120 D-FINE list aligned with 960 caches
    d960, e960, r960 = load_val()
    d1120 = []
    for c in cache:
        b = np.array(c["boxes"], np.float32) if c["boxes"] else np.empty((0, 4), np.float32)
        s = np.array(c["scores"], np.float32) if c["scores"] else np.empty(0, np.float32)
        l = np.array(c["labels"], np.int64) if c["labels"] else np.empty(0, np.int64)
        b, s, l = nms(b, s, l)
        d1120.append((int(c["image_id"]), int(c["ow"]), int(c["oh"]), b, s, l, c["file_name"]))
    assert [x[0] for x in d1120] == [x[0] for x in d960]

    gt = coco
    recs = []

    def run(name, d_use, skip, scale, dets):
        preds, nbox = fuse_val(d_use, e960, r960, skip, scale, dets)
        m = eval_map(preds, gt)
        rec = {"name": name, "mAP50": m, "n_box": nbox}
        recs.append(rec)
        print(f"[1120] {name:40s} mAP={m:.4f} boxes={nbox}", flush=True)
        json.dump({"recs": recs, "elapsed": time.time() - t0}, open(OUT / "dfine1120_wbf.json", "w"), indent=2)
        return rec

    run("D1120+E960+R960_d100", d1120, 0.001, None, 100)
    run("D1120+E960+R960_C3", d1120, 0.03, {AF: 0.7}, 300)
    run("D960+E960+R960_C3_ref", d960, 0.03, {AF: 0.7}, 300)

    # 4-source: D960 + D1120 + E + R  (treat D1120 as extra source, weight 1)
    # reuse fuse by stuffing D1120 into RF slot? better custom:
    from night_push_combo import wbf_one as _wbf

    preds4 = []
    n4 = 0
    for a, b, c, dnew in zip(d960, e960, r960, d1120):
        iid, ow, oh = a[0], a[1], a[2]
        src = [
            (a[3], a[4], a[5], 2.0),
            (b[3], b[4], b[5], 2.0),
            (c[3], c[4], c[5], 1.0),
            (dnew[3], dnew[4], dnew[5], 1.0),
        ]
        fb, fs, fl = _wbf(src, ow, oh, 0.03, {AF: 0.7})
        if len(fb) > 300:
            top = np.argsort(-fs)[:300]
            fb, fs, fl = fb[top], fs[top], fl[top]
        for box, sc, lab in zip(fb, fs, fl):
            x1, y1, x2, y2 = map(float, box)
            w, h = max(0.0, x2 - x1), max(0.0, y2 - y1)
            if w <= 0 or h <= 0:
                continue
            preds4.append({"image_id": iid, "category_id": int(lab), "bbox": [x1, y1, w, h], "score": float(sc)})
            n4 += 1
    m4 = eval_map(preds4, gt)
    recs.append({"name": "4src_D960_D1120_E_R_C3", "mAP50": m4, "n_box": n4})
    print(f"[1120] 4src_D960_D1120_E_R_C3                 mAP={m4:.4f} boxes={n4}", flush=True)
    json.dump({"recs": recs, "elapsed": time.time() - t0}, open(OUT / "dfine1120_wbf.json", "w"), indent=2)
    print(f"[1120] done {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
