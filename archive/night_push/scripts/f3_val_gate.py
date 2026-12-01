"""F3: E2 決定性測試 (強制 gate) - val 1512 圖完整管線 (推論→WBF[2,2,1]→export CSV) → harness 評.

Pass: mAP@0.5 in [0.7609, 0.7709] (0.7659 ± 0.005).
Fail: STOP, 禁止生成 test 集提交檔.

Pipeline (與 t2_test_inference.py 對齊, 但對 val set):
  1. 載入 3 模型 (DFINE + ECDet + RF-DETR-L, EMA 載入)
  2. 1512 圖推論 (3 模型)
  3. Per-model NMS 0.85 + WBF 2:2:1 iou=0.85 conf=avg
  4. xyxy → xywh, clip coords
  5. 寫 CSV: image_filename,label_id,x,y,w,h,confidence
  6. COCOeval vs val.json GT
  7. mAP@0.5 = precision[0,:,:,0,0].mean()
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
import t2_test_inference as t2

PROJECT_DIR = Path(__file__).resolve().parents[3]
VAL_DIR = PROJECT_DIR / "data" / "splits" / "images" / "val"
VAL_JSON = PROJECT_DIR / "data" / "splits" / "val.json"
OUTPUT_DIR = PROJECT_DIR / "ensemble" / "outputs" / "f3_val_gate"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
PRED_CSV = OUTPUT_DIR / "val_pred_3src_wbf.csv"
PRED_JSON = OUTPUT_DIR / "val_pred_3src_wbf.json"  # COCO 格式給 COCOeval
F3_REPORT = OUTPUT_DIR / "f3_report.json"

NMS_IOU = 0.85
WBF_IOU_THR = 0.85
WBF_SKIP_BOX_THR = 0.001
WBF_CONF_TYPE = "avg"
WBF_WEIGHTS = [2.0, 2.0, 1.0]
CONF_FLOOR = 0.001
MAX_DETS_PER_IMG = 100

# Target: 0.7659 ± 0.005
GATE_TARGET = 0.7659
GATE_TOL = 0.005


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
                    # Normalize to [0, 1] for WBF (REQUIRED by ensemble_boxes)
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
    print("=" * 80)
    print("F3: 強制 gate - val 1512 圖完整管線 (3 模型 + WBF[2,2,1] + CSV export + harness)")
    print(f"     Pass: mAP@0.5 in [{GATE_TARGET - GATE_TOL:.4f}, {GATE_TARGET + GATE_TOL:.4f}]")
    print("=" * 80)

    # 1. 載入 3 模型 (與 F1 對齊, 已驗證 EMA 載入)
    print("\n[F3.1] 載入 3 模型 (EMA 載入) ...", flush=True)
    dfine_model, dfine_post = t2.load_dfine()
    ecdet_model, ecdet_post = t2.load_ecdet()
    rfdetr_model = t2.load_rfdetr()
    print("[F3.1] 完成\n", flush=True)

    # 2. 載入 val GT
    coco_gt = COCO(str(VAL_JSON))
    image_ids = sorted(coco_gt.getImgIds())
    print(f"[F3.2] val 集: {len(image_ids)} 圖, 34 類, GT 已就位", flush=True)

    # 3. 推論 + WBF + CSV + COCO json
    csv_rows = []
    coco_results = []
    total_d = total_e = total_r = total_f = 0
    t_start = time.time()
    for idx, iid in enumerate(image_ids, 1):
        img_info = coco_gt.loadImgs(iid)[0]
        img_path = VAL_DIR / img_info["file_name"]
        if not img_path.exists():
            continue
        # 3 模型推論 (含 F2 過濾 + clip)
        b_d, s_d, l_d, ow_d, oh_d = t2.infer_dfine(dfine_model, dfine_post, img_path)
        b_e, s_e, l_e, ow_e, oh_e = t2.infer_ecdet(ecdet_model, ecdet_post, img_path)
        b_r, s_r, l_r, ow_r, oh_r = t2.infer_rfdetr(rfdetr_model, img_path)
        ow, oh = ow_d, oh_d
        # per-model NMS
        b_d, s_d, l_d = class_aware_nms(b_d, s_d, l_d, NMS_IOU)
        b_e, s_e, l_e = class_aware_nms(b_e, s_e, l_e, NMS_IOU)
        b_r, s_r, l_r = class_aware_nms(b_r, s_r, l_r, NMS_IOU)
        total_d += len(b_d); total_e += len(b_e); total_r += len(b_r)
        # WBF
        fb, fs, fl = wbf3_per_image((b_d, s_d, l_d), (b_e, s_e, l_e), (b_r, s_r, l_r), ow, oh)
        # conf floor
        m = fs >= CONF_FLOOR
        fb, fs, fl = fb[m], fs[m], fl[m]
        # top-100
        if len(fb) > MAX_DETS_PER_IMG:
            top = np.argsort(-fs)[:MAX_DETS_PER_IMG]
            fb, fs, fl = fb[top], fs[top], fl[top]
        total_f += len(fb)
        # xyxy → xywh + clip + write
        for box, score, label in zip(fb, fs, fl):
            x1, y1, x2, y2 = box
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(ow, x2), min(oh, y2)
            w, h = max(0, x2 - x1), max(0, y2 - y1)
            if w <= 0 or h <= 0:
                continue
            csv_rows.append({
                "image_filename": img_info["file_name"],
                "label_id": int(label),
                "x": float(x1), "y": float(y1), "w": float(w), "h": float(h),
                "confidence": float(score),
            })
            coco_results.append({
                "image_id": int(iid),
                "category_id": int(label),
                "bbox": [float(x1), float(y1), float(w), float(h)],
                "score": float(score),
            })
        if idx % 100 == 0 or idx == len(image_ids):
            elapsed = time.time() - t_start
            ips = idx / max(elapsed, 0.01)
            print(f"  [{idx}/{len(image_ids)}] {elapsed:.1f}s, {ips:.2f} img/s "
                  f"(d={total_d} e={total_e} r={total_r} fused={total_f})", flush=True)

    # 4. 寫 CSV + COCO json
    import csv as _csv
    with open(PRED_CSV, "w", newline="", encoding="utf-8") as f:
        w = _csv.DictWriter(f, fieldnames=["image_filename", "label_id", "x", "y", "w", "h", "confidence"])
        w.writeheader()
        for row in csv_rows:
            w.writerow(row)
    with open(PRED_JSON, "w") as f:
        json.dump(coco_results, f)
    print(f"\n[F3.3] CSV: {PRED_CSV} ({os.path.getsize(PRED_CSV)/1e6:.2f} MB, {len(csv_rows)} rows)", flush=True)
    print(f"        COCO json: {PRED_JSON} ({os.path.getsize(PRED_JSON)/1e6:.2f} MB)", flush=True)

    # 5. COCOeval
    print("\n[F3.4] COCO eval (val GT) ...", flush=True)
    coco_dt = coco_gt.loadRes(coco_results)
    coco_eval = COCOeval(coco_gt, coco_dt, "bbox")
    coco_eval.params.imgIds = image_ids
    coco_eval.params.iouThrs = np.array([0.5])
    coco_eval.params.maxDets = [100]
    coco_eval.evaluate()
    coco_eval.accumulate()
    precision = coco_eval.eval["precision"][0, :, :, 0, 0]  # [R=101, K=34]
    per_class_ap = np.mean(precision, axis=0)
    mAP_50 = float(np.mean(per_class_ap))
    print(f"\n[F3.5] mAP@0.5 = {mAP_50:.4f}")
    print(f"  Target: {GATE_TARGET} ± {GATE_TOL}")
    print(f"  Pass range: [{GATE_TARGET - GATE_TOL:.4f}, {GATE_TARGET + GATE_TOL:.4f}]")
    passed = (GATE_TARGET - GATE_TOL) <= mAP_50 <= (GATE_TARGET + GATE_TOL)
    print(f"  Verdict: {'PASS ✓' if passed else 'FAIL ✗'}")

    # 6. Per-class AP
    print(f"\n  Per-class AP@0.5:")
    for cid, cinfo in sorted(coco_gt.cats.items()):
        ap = per_class_ap[cid]
        print(f"    {cid:2d} {cinfo['name']:30s}  {ap:.4f}")

    # 7. Report
    report = {
        "n_imgs": len(image_ids),
        "n_rows": len(csv_rows),
        "n_fused_boxes": total_f,
        "boxes_per_model": {"dfine": total_d, "ecdet": total_e, "rfdetr": total_r},
        "mAP_50": mAP_50,
        "gate_target": GATE_TARGET,
        "gate_tol": GATE_TOL,
        "passed": passed,
        "per_class_ap": {cid: float(per_class_ap[cid]) for cid in range(34)},
        "config": {
            "nms_iou": NMS_IOU,
            "wbf_iou_thr": WBF_IOU_THR,
            "wbf_weights": WBF_WEIGHTS,
            "wbf_conf_type": WBF_CONF_TYPE,
            "conf_floor": CONF_FLOOR,
            "max_per_img": MAX_DETS_PER_IMG,
        },
        "csv_path": str(PRED_CSV),
        "coco_json_path": str(PRED_JSON),
    }
    with open(F3_REPORT, "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\n  Report: {F3_REPORT}")
    print("=" * 80)
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
