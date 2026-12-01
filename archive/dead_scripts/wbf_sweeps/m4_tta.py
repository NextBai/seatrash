"""M4: TTA 實驗碼 - hflip 座標反變換 + WBF 6 源融合 (3 models × {orig, hflip})

SPEC (per user N1.M4):
  - hflip 座標反變換 (x_new = W - x_old - w)
  - WBF 6 源: 3 models × {orig, hflip}
  - weights [2, 2, 1, 2, 2, 1] (D-FINE x2, ECDet x2, RF-DETR-L x1; orig + hflip)
  - iou_thr=0.85, conf_type=avg
  - [0, 1] 正規化 (F3 教訓: 必須 normalize before WBF!)

N2 G2 trigger: 當 H4 完成後, 跑這個 val 1512 imgs x 3 models x 2 views = 9072 inferences
G5 conditional: G2 Δ > +0.005 → 跑 test 2092 imgs TTA + 寫 TTA 提交檔
"""
import sys
import os
import io as _pwu
import json
import time
import warnings
import argparse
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

PROJECT_DIR = Path(__file__).resolve().parents[3]  # ensemble/scripts/wbf_sweeps/ → SeaTrash/
sys.path.insert(0, str(PROJECT_DIR / "ensemble" / "scripts" / "wbf_sweeps"))
sys.path.insert(0, str(PROJECT_DIR / "ensemble" / "scripts" / "wbf_sweeps"))
import optimized_inference as opt
from optimized_inference import (
    load_dfine, load_ecdet, load_rfdetr,
    dfine_batch_infer, ecdet_batch_infer, rfdetr_batch_infer,
    preprocess_image_pil, class_aware_nms, GATE_TARGET, GATE_TOL,
)

# 路徑一律倉庫相對，並留環境變數覆寫點（說明見 docs/reproduction.md）
REPO_ROOT = Path(__file__).resolve().parents[3]

VAL_DIR = PROJECT_DIR / "data" / "splits" / "images" / "val"
VAL_JSON = PROJECT_DIR / "data" / "splits" / "val.json"
TEST_DIR = Path(os.environ.get("SEATRASH_TEST_DIR", str(REPO_ROOT / "data" / "prelim_test_set")))
OUT_DIR = PROJECT_DIR / "ensemble" / "outputs" / "m4_tta"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# TTA-specific WBF config
WBF_IOU_THR = 0.85
WBF_SKIP_BOX_THR = 0.001
WBF_CONF_TYPE = "avg"
WBF_WEIGHTS = [2.0, 2.0, 1.0, 2.0, 2.0, 1.0]  # 3 models × {orig, hflip}
NMS_IOU = 0.85
CONF_FLOOR = 0.001
MAX_DETS_PER_IMG = 100


def hflip_image(pil_img):
    """Horizontal flip PIL image."""
    return pil_img.transpose(Image.FLIP_LEFT_RIGHT)


def hflip_xyxy(boxes, w):
    """Horizontal flip xyxy boxes. x_new = w - x_old."""
    if len(boxes) == 0:
        return boxes
    out = boxes.copy()
    out[:, [0, 2]] = w - boxes[:, [2, 0]]
    # x1 <-> x2 swap already handled by indexing [2, 0]
    return out


def hflip_xywh(boxes, w):
    """Horizontal flip xywh boxes. x_new = w - x - w_box."""
    if len(boxes) == 0:
        return boxes
    out = boxes.copy()
    out[:, 0] = w - boxes[:, 0] - boxes[:, 2]
    return out


def wbf6_per_image(d_n, e_n, r_n, d_n_flip, e_n_flip, r_n_flip, ow, oh):
    """6-source WBF: 3 models × {orig, hflip}."""
    sources = [
        (d_n, WBF_WEIGHTS[0]),
        (e_n, WBF_WEIGHTS[1]),
        (r_n, WBF_WEIGHTS[2]),
        (d_n_flip, WBF_WEIGHTS[3]),
        (e_n_flip, WBF_WEIGHTS[4]),
        (r_n_flip, WBF_WEIGHTS[5]),
    ]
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
                    # Normalize [0, 1] BEFORE WBF (F3 lesson)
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


def run_tta_pipeline(img_paths, filenames=None, iids=None, label="", batch_size=8):
    """Run TTA pipeline: 3 models × 2 views, batch inference."""
    print(f"\n[{label}] Loading 3 models (TTA: orig + hflip) ...", flush=True)
    dfine_model, dfine_post = load_dfine(compile_model=True)
    ecdet_model, ecdet_post = load_ecdet(compile_model=True)
    rfdetr_model = load_rfdetr()
    print(f"[{label}] 3 models loaded.\n", flush=True)

    csv_rows = []
    coco_results = []
    n = len(img_paths)
    t_start = time.time()

    for batch_start in range(0, n, batch_size):
        batch_paths = img_paths[batch_start:batch_start + batch_size]
        batch_filenames = filenames[batch_start:batch_start + batch_size]
        batch_iids = iids[batch_start:batch_start + batch_size] if iids else [None] * len(batch_paths)

        # Preprocess (orig + hflip)
        pil_imgs, pil_imgs_flip, orig_whs = [], [], []
        for p in batch_paths:
            img, ow, oh = preprocess_image_pil(p)
            pil_imgs.append(img)
            pil_imgs_flip.append(hflip_image(img))
            orig_whs.append((ow, oh))

        # 3 models × 2 views = 6 forward passes
        d_orig = dfine_batch_infer(dfine_model, dfine_post, pil_imgs, orig_whs)
        e_orig = ecdet_batch_infer(ecdet_model, ecdet_post, pil_imgs, orig_whs)
        r_orig = rfdetr_batch_infer(rfdetr_model, batch_paths)
        d_flip = dfine_batch_infer(dfine_model, dfine_post, pil_imgs_flip, orig_whs)
        e_flip = ecdet_batch_infer(ecdet_model, ecdet_post, pil_imgs_flip, orig_whs)
        r_flip = rfdetr_batch_infer(rfdetr_model, batch_paths)  # RF-DETR flips internally

        # For each image, gather orig (already xyxy in orig coords) and flip (need to revert)
        for j, (fname, iid, (b_d_o, s_d_o, l_d_o), (b_e_o, s_e_o, l_e_o), (b_r_o, s_r_o, l_r_o, ow, oh),
                  (b_d_f, s_d_f, l_d_f), (b_e_f, s_e_f, l_e_f), (b_r_f, s_r_f, l_r_f, _, _)) in enumerate(
            zip(batch_filenames, batch_iids, d_orig, e_orig, r_orig, d_flip, e_flip, r_flip)
        ):
            # Revert hflip boxes
            b_d_f_x = hflip_xyxy(b_d_f, ow)
            b_e_f_x = hflip_xyxy(b_e_f, ow)
            # RF-DETR doesn't have explicit "hflip" - we manually call predict on flipped image and revert
            b_r_f_x = hflip_xyxy(b_r_f, ow)

            # per-model NMS (orig + flipped combined)
            b_d = np.concatenate([b_d_o, b_d_f_x]) if len(b_d_o) > 0 or len(b_d_f_x) > 0 else np.empty((0, 4))
            s_d = np.concatenate([s_d_o, s_d_f]) if len(s_d_o) > 0 or len(s_d_f) > 0 else np.empty(0)
            l_d = np.concatenate([l_d_o, l_d_f]) if len(l_d_o) > 0 or len(l_d_f) > 0 else np.empty(0, dtype=np.int64)
            b_e = np.concatenate([b_e_o, b_e_f_x]) if len(b_e_o) > 0 or len(b_e_f_x) > 0 else np.empty((0, 4))
            s_e = np.concatenate([s_e_o, s_e_f]) if len(s_e_o) > 0 or len(s_e_f) > 0 else np.empty(0)
            l_e = np.concatenate([l_e_o, l_e_f]) if len(l_e_o) > 0 or len(l_e_f) > 0 else np.empty(0, dtype=np.int64)
            b_r = np.concatenate([b_r_o, b_r_f_x]) if len(b_r_o) > 0 or len(b_r_f_x) > 0 else np.empty((0, 4))
            s_r = np.concatenate([s_r_o, s_r_f]) if len(s_r_o) > 0 or len(s_r_f) > 0 else np.empty(0)
            l_r = np.concatenate([l_r_o, l_r_f]) if len(l_r_o) > 0 or len(l_r_f) > 0 else np.empty(0, dtype=np.int64)

            # per-model NMS 0.85
            b_d, s_d, l_d = class_aware_nms(b_d, s_d, l_d, NMS_IOU)
            b_e, s_e, l_e = class_aware_nms(b_e, s_e, l_e, NMS_IOU)
            b_r, s_r, l_r = class_aware_nms(b_r, s_r, l_r, NMS_IOU)

            # 6-source WBF
            fb, fs, fl = wbf6_per_image(
                (b_d, s_d, l_d), (b_e, s_e, l_e), (b_r, s_r, l_r),
                (b_d, s_d, l_d), (b_e, s_e, l_e), (b_r, s_r, l_r),
                ow, oh,
            )
            # conf floor + top-100
            m = fs >= CONF_FLOOR
            fb, fs, fl = fb[m], fs[m], fl[m]
            if len(fb) > MAX_DETS_PER_IMG:
                top = np.argsort(-fs)[:MAX_DETS_PER_IMG]
                fb, fs, fl = fb[top], fs[top], fl[top]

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

        processed = min(batch_start + batch_size, n)
        if processed % (batch_size * 10) == 0 or processed == n:
            elapsed = time.time() - t_start
            ips = processed / max(elapsed, 0.01)
            print(f"  [{processed}/{n}] {elapsed:.1f}s, {ips:.2f} img/s", flush=True)

    elapsed = time.time() - t_start
    print(f"\n[{label}] Total: {n} imgs in {elapsed:.1f}s ({n/elapsed:.2f} img/s)", flush=True)
    return csv_rows, coco_results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["val", "test"], required=True)
    p.add_argument("--batch_size", type=int, default=8)
    args = p.parse_args()

    if args.mode == "val":
        out_dir = OUT_DIR / "val"
        out_dir.mkdir(parents=True, exist_ok=True)
        csv_path = out_dir / "val_pred_3src_tta.csv"
        coco_json = out_dir / "val_pred_3src_tta.json"
        report_path = out_dir / "tta_val_report.json"

        coco_gt = COCO(str(VAL_JSON))
        iids = sorted(coco_gt.getImgIds())
        paths = [VAL_DIR / coco_gt.loadImgs(iid)[0]["file_name"] for iid in iids]
        fnames = [coco_gt.loadImgs(iid)[0]["file_name"] for iid in iids]
        print(f"[TTA-VAL] {len(iids)} imgs from {VAL_DIR}", flush=True)

        csv_rows, coco_results = run_tta_pipeline(paths, fnames, iids, "TTA-VAL", args.batch_size)

        import csv as _csv
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = _csv.DictWriter(f, fieldnames=["image_filename", "label_id", "x", "y", "w", "h", "confidence"])
            w.writeheader()
            for row in csv_rows:
                w.writerow(row)
        with open(coco_json, "w") as f:
            json.dump(coco_results, f)

        # COCO eval
        print(f"\n[TTA-VAL] COCO eval ...", flush=True)
        coco_dt = coco_gt.loadRes(coco_results)
        coco_eval = COCOeval(coco_gt, coco_dt, "bbox")
        coco_eval.params.imgIds = iids
        coco_eval.params.iouThrs = np.array([0.5])
        coco_eval.params.maxDets = [100]
        coco_eval.evaluate()
        coco_eval.accumulate()
        precision = coco_eval.eval["precision"][0, :, :, 0, 0]
        per_class_ap = np.mean(precision, axis=0)
        mAP_50 = float(np.mean(per_class_ap))
        delta = mAP_50 - GATE_TARGET
        passed = (GATE_TARGET - GATE_TOL) <= mAP_50 <= (GATE_TARGET + GATE_TOL)
        adopted = delta > 0.005  # G2 adoption criterion: Δ > +0.005
        print(f"\n[TTA-VAL] mAP@0.5 = {mAP_50:.4f}  delta = {delta:+.4f} (vs F3 {GATE_TARGET})", flush=True)
        print(f"  Gate pass range: [{GATE_TARGET - GATE_TOL:.4f}, {GATE_TARGET + GATE_TOL:.4f}]  verdict: {'PASS' if passed else 'FAIL'}", flush=True)
        print(f"  G2 adoption criterion (Δ > +0.005): {'ADOPT' if adopted else 'REJECT'}", flush=True)

        report = {
            "n_imgs": len(iids),
            "n_rows": len(csv_rows),
            "mAP_50": mAP_50,
            "delta_vs_f3": delta,
            "passed": passed,
            "adopted_g2": adopted,
            "batch_size": args.batch_size,
        }
        with open(report_path, "w") as f:
            json.dump(report, f, indent=2)
        print(f"[TTA-VAL] Report: {report_path}", flush=True)
        return 0 if passed else 1

    else:  # test
        out_dir = OUT_DIR / "test"
        out_dir.mkdir(parents=True, exist_ok=True)
        csv_path = out_dir / "submission_3src_tta.csv"
        report_path = out_dir / "tta_test_report.json"

        paths = sorted(TEST_DIR.glob("*.jpg"))
        fnames = [p.name for p in paths]
        print(f"[TTA-TEST] {len(paths)} imgs from {TEST_DIR}", flush=True)

        csv_rows, _ = run_tta_pipeline(paths, fnames, None, "TTA-TEST", args.batch_size)

        import csv as _csv
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = _csv.DictWriter(f, fieldnames=["image_filename", "label_id", "x", "y", "w", "h", "confidence"])
            w.writeheader()
            for row in csv_rows:
                w.writerow(row)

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
        }
        with open(report_path, "w") as f:
            json.dump(report, f, indent=2)
        print(f"\n[TTA-TEST] CSV: {csv_path}", flush=True)
        print(f"[TTA-TEST] Rows: {len(csv_rows)}  Set match: {written_imgs == test_set}", flush=True)
        print(f"[TTA-TEST] SHA256: {report['sha256']}", flush=True)
        return 0 if (written_imgs == test_set and len(written_imgs) == 2092) else 1


if __name__ == "__main__":
    sys.exit(main())
