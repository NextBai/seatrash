"""P4: 自適應 TTA - 逐圖決策是否啟用 6 源 TTA.

P4 spec:
  - 逐圖決策: 3 源融合後「困難圖」(定義: 融合框數 < 5 或 top-1 conf < 0.15)
            才啟用 6 源 TTA 結果, 其餘用 3 源
  - 採納門檻: val ≥ +0.003 (vs F3 0.7624, 目標 ≥ 0.7654)
  - 全程確定性、可重現
"""
import sys
import os
import io as _pwu
import json
import time
import warnings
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
import torchvision.ops as tvops
from pathlib import Path
from PIL import Image
from ensemble_boxes import weighted_boxes_fusion
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

PROJECT_DIR = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_DIR / "ensemble" / "scripts" / "wbf_sweeps"))
import optimized_inference as opt
from optimized_inference import (
    load_dfine, load_ecdet, load_rfdetr,
    dfine_batch_infer, ecdet_batch_infer, rfdetr_batch_infer,
    preprocess_image_pil, class_aware_nms, GATE_TARGET,
)
from m4_tta import wbf6_per_image, hflip_image, hflip_xyxy

VAL_DIR = PROJECT_DIR / "data" / "splits" / "images" / "val"
VAL_JSON = PROJECT_DIR / "data" / "splits" / "val.json"
OUT_DIR = PROJECT_DIR / "ensemble" / "outputs" / "p4_adaptive_tta"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# P4 config
NMS_IOU = 0.85
WBF_IOU_THR = 0.85
WBF_WEIGHTS_3 = [2.0, 2.0, 1.0]  # 3 source (D, E, R)
WBF_WEIGHTS_6 = [2.0, 2.0, 1.0, 2.0, 2.0, 1.0]  # 6 source (D, E, R × orig, hflip)
NMS_PER_MODEL = 0.85
CONF_FLOOR = 0.001
MAX_DETS_PER_IMG = 100
BATCH_SIZE = 8

# Difficulty thresholds
DIFFICULT_MIN_BOXES = 5  # n_boxes < 5 → difficult
DIFFICULT_MIN_TOP1_CONF = 0.15  # top-1 conf < 0.15 → difficult

# Adoption threshold
ADOPT_DELTA = 0.003  # need val mAP >= F3 + 0.003 = 0.7654
F3_BASELINE = 0.7624


def wbf3_per_image(d_n, e_n, r_n, ow, oh):
    """3-source WBF per image."""
    sources = [(d_n, WBF_WEIGHTS_3[0]), (e_n, WBF_WEIGHTS_3[1]), (r_n, WBF_WEIGHTS_3[2])]
    fused_b, fused_s, fused_l = [], [], []
    for cls_id in range(34):
        bl, sl, wl = [], [], []
        for src, w in sources:
            b, s, l = src
            m = l == cls_id
            if m.any():
                ba = b[m].copy()
                sa = s[m]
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
            skip_box_thr=0.001,
            conf_type="avg",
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


def main():
    print("=" * 80, flush=True)
    print(f"P4: 自適應 TTA - 逐圖決策 3 源 / 6 源", flush=True)
    print(f"  Difficult = (n_boxes<5) OR (top-1 conf<0.15)", flush=True)
    print(f"  Adopt Δ >= {ADOPT_DELTA} (target mAP >= {F3_BASELINE + ADOPT_DELTA:.4f})", flush=True)
    print("=" * 80, flush=True)

    # Load models
    print("\n[P4.1] Loading 3 models ...", flush=True)
    dfine_model, dfine_post = load_dfine(compile_model=False)
    ecdet_model, ecdet_post = load_ecdet(compile_model=False)
    rfdetr_model = load_rfdetr()
    print(f"  loaded.", flush=True)

    coco_gt = COCO(str(VAL_JSON))
    image_ids = sorted(coco_gt.getImgIds())
    print(f"  val imgs: {len(image_ids)}", flush=True)

    # First pass: 3-source WBF for all images, identify difficult
    print(f"\n[P4.2] Pass 1: 3-source WBF on all val imgs ...", flush=True)
    t_start = time.time()
    f3_results = {}  # iid → (boxes, scores, labels) per image
    for batch_start in range(0, len(image_ids), BATCH_SIZE):
        batch_iids = image_ids[batch_start:batch_start + BATCH_SIZE]
        batch_paths = [VAL_DIR / coco_gt.loadImgs(iid)[0]["file_name"] for iid in batch_iids]
        pil_imgs, orig_whs = [], []
        for p in batch_paths:
            img, ow, oh = preprocess_image_pil(p)
            pil_imgs.append(img)
            orig_whs.append((ow, oh))
        d_results = dfine_batch_infer(dfine_model, dfine_post, pil_imgs, orig_whs)
        e_results = ecdet_batch_infer(ecdet_model, ecdet_post, pil_imgs, orig_whs)
        r_results = rfdetr_batch_infer(rfdetr_model, batch_paths)
        for j, iid in enumerate(batch_iids):
            b_d, s_d, l_d = d_results[j]
            b_e, s_e, l_e = e_results[j]
            b_r, s_r, l_r, _, _ = r_results[j]
            b_d, s_d, l_d = class_aware_nms(b_d, s_d, l_d, NMS_PER_MODEL)
            b_e, s_e, l_e = class_aware_nms(b_e, s_e, l_e, NMS_PER_MODEL)
            b_r, s_r, l_r = class_aware_nms(b_r, s_r, l_r, NMS_PER_MODEL)
            ow, oh = orig_whs[j]
            fb, fs, fl = wbf3_per_image((b_d, s_d, l_d), (b_e, s_e, l_e), (b_r, s_r, l_r), ow, oh)
            m = fs >= CONF_FLOOR
            fb, fs, fl = fb[m], fs[m], fl[m]
            if len(fb) > MAX_DETS_PER_IMG:
                order = np.argsort(-fs)[:MAX_DETS_PER_IMG]
                fb, fs, fl = fb[order], fs[order], fl[order]
            f3_results[iid] = (fb, fs, fl)
        if (batch_start // BATCH_SIZE + 1) % 20 == 0:
            elapsed = time.time() - t_start
            print(f"  pass1 [{batch_start + BATCH_SIZE}/{len(image_ids)}] {elapsed:.1f}s", flush=True)

    # Identify difficult
    difficult_iids = []
    for iid, (fb, fs, fl) in f3_results.items():
        n_boxes = len(fb)
        top1_conf = float(fs.max()) if len(fs) > 0 else 0.0
        if n_boxes < DIFFICULT_MIN_BOXES or top1_conf < DIFFICULT_MIN_TOP1_CONF:
            difficult_iids.append(iid)
    print(f"\n  Difficult imgs: {len(difficult_iids)} / {len(image_ids)} ({100*len(difficult_iids)/len(image_ids):.1f}%)", flush=True)

    # Second pass: 6-source TTA for difficult imgs
    print(f"\n[P4.3] Pass 2: 6-source TTA on {len(difficult_iids)} difficult imgs ...", flush=True)
    t0 = time.time()
    for batch_start in range(0, len(difficult_iids), BATCH_SIZE):
        batch_iids = difficult_iids[batch_start:batch_start + BATCH_SIZE]
        batch_paths = [VAL_DIR / coco_gt.loadImgs(iid)[0]["file_name"] for iid in batch_iids]
        pil_imgs, pil_imgs_flip, orig_whs = [], [], []
        for p in batch_paths:
            img, ow, oh = preprocess_image_pil(p)
            pil_imgs.append(img)
            pil_imgs_flip.append(hflip_image(img))
            orig_whs.append((ow, oh))
        d_orig = dfine_batch_infer(dfine_model, dfine_post, pil_imgs, orig_whs)
        e_orig = ecdet_batch_infer(ecdet_model, ecdet_post, pil_imgs, orig_whs)
        r_orig = rfdetr_batch_infer(rfdetr_model, batch_paths)
        d_flip = dfine_batch_infer(dfine_model, dfine_post, pil_imgs_flip, orig_whs)
        e_flip = ecdet_batch_infer(ecdet_model, ecdet_post, pil_imgs_flip, orig_whs)
        r_flip = rfdetr_batch_infer(rfdetr_model, batch_paths)
        for j, iid in enumerate(batch_iids):
            ow, oh = orig_whs[j]
            # Revert hflip
            b_d_f = hflip_xyxy(d_flip[j][0], ow)
            b_e_f = hflip_xyxy(e_flip[j][0], ow)
            b_r_f = hflip_xyxy(r_flip[j][0], ow)
            # NMS
            b_d_o, s_d_o, l_d_o = class_aware_nms(d_orig[j][0], d_orig[j][1], d_orig[j][2], NMS_PER_MODEL)
            b_e_o, s_e_o, l_e_o = class_aware_nms(e_orig[j][0], e_orig[j][1], e_orig[j][2], NMS_PER_MODEL)
            b_r_o, s_r_o, l_r_o = class_aware_nms(r_orig[j][0], r_orig[j][1], r_orig[j][2], NMS_PER_MODEL)
            b_d_f, s_d_f, l_d_f = class_aware_nms(b_d_f, d_flip[j][1], d_flip[j][2], NMS_PER_MODEL)
            b_e_f, s_e_f, l_e_f = class_aware_nms(b_e_f, e_flip[j][1], e_flip[j][2], NMS_PER_MODEL)
            b_r_f, s_r_f, l_r_f = class_aware_nms(b_r_f, r_flip[j][1], r_flip[j][2], NMS_PER_MODEL)
            # 6-source WBF
            fb, fs, fl = wbf6_per_image(
                (b_d_o, s_d_o, l_d_o), (b_e_o, s_e_o, l_e_o), (b_r_o, s_r_o, l_r_o),
                (b_d_f, s_d_f, l_d_f), (b_e_f, s_e_f, l_e_f), (b_r_f, s_r_f, l_r_f),
                ow, oh,
            )
            m = fs >= CONF_FLOOR
            fb, fs, fl = fb[m], fs[m], fl[m]
            if len(fb) > MAX_DETS_PER_IMG:
                top = np.argsort(-fs)[:MAX_DETS_PER_IMG]
                fb, fs, fl = fb[top], fs[top], fl[top]
            f3_results[iid] = (fb, fs, fl)
        elapsed = time.time() - t0
        print(f"  pass2 [{batch_start + BATCH_SIZE}/{len(difficult_iids)}] {elapsed:.1f}s", flush=True)

    # Build COCO results
    print(f"\n[P4.4] Building COCO results ...", flush=True)
    coco_results = []
    for iid, (fb, fs, fl) in f3_results.items():
        img_info = coco_gt.loadImgs(iid)[0]
        ow, oh = img_info["width"], img_info["height"]
        for box, score, label in zip(fb, fs, fl):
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

    # COCO eval
    print(f"\n[P4.5] COCO eval ...", flush=True)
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
    delta_vs_f3 = mAP_50 - F3_BASELINE
    adopted = delta_vs_f3 >= ADOPT_DELTA
    print(f"\n[P4.6] mAP@0.5 = {mAP_50:.4f}  Δ vs F3 {F3_BASELINE}: {delta_vs_f3:+.4f}", flush=True)
    print(f"  Adopt criterion Δ >= {ADOPT_DELTA}: {'ADOPT' if adopted else 'REJECT'}", flush=True)

    report = {
        "n_imgs": len(image_ids),
        "n_difficult": len(difficult_iids),
        "mAP_50": mAP_50,
        "delta_vs_f3": delta_vs_f3,
        "adopted": adopted,
        "f3_baseline": F3_BASELINE,
    }
    with open(OUT_DIR / "p4_report.json", "w") as f:
        json.dump(report, f, indent=2)
    print(f"[P4] Report: {OUT_DIR / 'p4_report.json'}", flush=True)
    return 0 if adopted else 1


if __name__ == "__main__":
    sys.exit(main())
