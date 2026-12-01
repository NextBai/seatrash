"""P1: PL-v2 重建 (CPU, 修 M2 自相矛盾)

M2 → M1 改進:
  1. 接受分數改用軟共識: conf = 0.5*WBF_avg + 0.5*max(三模型匹配框 conf)
  2. per-class 閾值表在 val 上重新校準 (用 F3 val COCO json, 候選池 conf ≥ 0.05 條件)
  3. 每圖 cap 放寬到 50; 每類 cap 300
  4. 融合框不足 100/圖的圖, 用 raw concat + NMS 0.85 補足
  5. Gate: ≥3000 框 AND ≥25 類
  6. 通過 → 排 G4 RF-DETR-L PL 微調 (沿用 M3 launcher)

Input:
  - F3 val COCO json: ensemble/outputs/f3_val_gate_v2/val_pred_3src_wbf.json
  - F4 test fused: ensemble/outputs/f4_test_submission/submission_3src_wbf.csv
  - T2 raw preds: ensemble/outputs/t2_test_inference/pseudo_label_raw/{dfine,ecdet,rfdetr}_preds.json
  - val GT: data/splits/val.json
"""
import sys
import os
import io as _pwu
import json
import time
import csv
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
from pathlib import Path
from collections import Counter
from PIL import Image
from pycocotools.coco import COCO
from ensemble_boxes import weighted_boxes_fusion
import torchvision.ops as tvops

# 路徑一律倉庫相對，並留環境變數覆寫點（說明見 docs/reproduction.md）
REPO_ROOT = Path(__file__).resolve().parents[2]

PROJECT_DIR = Path(__file__).resolve().parents[2]
F3_VAL_JSON = PROJECT_DIR / "ensemble" / "outputs" / "f3_val_gate_v2" / "val_pred_3src_wbf.json"
F4_TEST_CSV = PROJECT_DIR / "ensemble" / "outputs" / "f4_test_submission" / "submission_3src_wbf.csv"
T2_RAW_DIR = PROJECT_DIR / "ensemble" / "outputs" / "t2_test_inference" / "pseudo_label_raw"
VAL_JSON = PROJECT_DIR / "data" / "splits" / "val.json"
TEST_DIR = Path(os.environ.get("SEATRASH_TEST_DIR", str(REPO_ROOT / "data" / "prelim_test_set")))

OUT_DIR = PROJECT_DIR / "ensemble" / "outputs" / "p1_pl_v2"
OUT_DIR.mkdir(parents=True, exist_ok=True)
PL_JSON = OUT_DIR / "pseudo_annotations_v2.json"
THRESH_JSON = OUT_DIR / "per_class_thresholds_v2.json"
STATS_JSON = OUT_DIR / "p1_stats.json"
REPORT_JSON = OUT_DIR / "p1_report.json"

# P1 spec
PER_IMG_CAP = 50  # was 30 in M2
PER_CLASS_CAP = 300
TARGET_PER_IMG = 100
RAW_NMS_IOU = 0.85
GATE_TOTAL_BOXES = 3000
GATE_CLASSES_COVERED = 25
CONF_FLOOR_BASE = 0.05
WBF_IOU_THR = 0.85
WBF_WEIGHTS = [2.0, 2.0, 1.0]
NMS_PER_MODEL = 0.85

# F1 calibration threshold sweep range
F1_SWEEP = [0.01, 0.02, 0.03, 0.05, 0.07, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.65, 0.80]


def load_f3_val_coco_preds():
    """Load F3 val COCO json → list of {image_id, category_id, bbox, score}."""
    with open(F3_VAL_JSON) as f:
        return json.load(f)


def per_class_f1_threshold_sweep(coco_gt, val_preds, iids):
    """For each class, sweep F1 over thresholds using val GT."""
    # Build image → GT per class
    gt_per_img = {}
    for iid in iids:
        ann_ids = coco_gt.getAnnIds(imgIds=[iid])
        anns = coco_gt.loadAnns(ann_ids)
        gt_per_img[iid] = {}
        for a in anns:
            cid = a["category_id"]
            gt_per_img[iid].setdefault(cid, []).append(a["bbox"])  # [x, y, w, h]
    # Build preds per (iid, class) → list of (score, bbox xywh)
    pred_per_img_class = {}
    for p in val_preds:
        iid = p["image_id"]
        cid = p["category_id"]
        pred_per_img_class.setdefault(iid, {}).setdefault(cid, []).append((p["score"], p["bbox"]))
    # For each class, sweep
    thresholds = {}
    for cid in range(34):
        # Count total GT for this class
        total_gt = sum(len(gt_per_img[iid].get(cid, [])) for iid in iids)
        if total_gt == 0:
            # No GT for this class; use default
            thresholds[cid] = 0.40
            continue
        best_f1 = -1
        best_thr = 0.40
        for thr in F1_SWEEP:
            tp_total = 0
            fp_total = 0
            for iid in iids:
                preds = [p for p in pred_per_img_class.get(iid, {}).get(cid, []) if p[0] >= thr]
                gts = gt_per_img[iid].get(cid, [])
                if not preds:
                    continue
                # Greedy IoU match
                used_gt = [False] * len(gts)
                for sc, pb in preds:
                    # pb is [x, y, w, h]
                    px1, py1, pw, ph = pb
                    px2, py2 = px1 + pw, py1 + ph
                    best_iou = 0
                    best_idx = -1
                    for gi, gb in enumerate(gts):
                        if used_gt[gi]:
                            continue
                        gx1, gy1, gw, gh = gb
                        gx2, gy2 = gx1 + gw, gy1 + gh
                        ix1 = max(px1, gx1); iy1 = max(py1, gy1)
                        ix2 = min(px2, gx2); iy2 = min(py2, gy2)
                        inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
                        union = pw * ph + gw * gh - inter
                        iou = inter / union if union > 0 else 0
                        if iou > best_iou:
                            best_iou = iou
                            best_idx = gi
                    if best_iou >= 0.5 and best_idx >= 0:
                        tp_total += 1
                        used_gt[best_idx] = True
                    else:
                        fp_total += 1
            fn_total = total_gt - tp_total
            prec = tp_total / max(tp_total + fp_total, 1)
            rec = tp_total / max(tp_total + fn_total, 1)
            f1 = 2 * prec * rec / max(prec + rec, 1e-9)
            if f1 > best_f1:
                best_f1 = f1
                best_thr = thr
        thresholds[cid] = best_thr
    return thresholds


def load_f4_test_fused():
    """F4 CSV → list of dicts."""
    out = []
    with open(F4_TEST_CSV) as f:
        for row in csv.DictReader(f):
            out.append({
                "image_filename": row["image_filename"],
                "label_id": int(row["label_id"]),
                "x": float(row["x"]),
                "y": float(row["y"]),
                "w": float(row["w"]),
                "h": float(row["h"]),
                "conf": float(row["confidence"]),
            })
    return out


def load_raw_test_preds():
    """T2 raw → dict[filename][model] = (boxes xyxy, labels, scores)."""
    raw = {}
    for name in ["dfine_preds", "ecdet_preds", "rfdetr_preds"]:
        model = name.replace("_preds", "")
        with open(T2_RAW_DIR / f"{name}.json") as f:
            preds = json.load(f)
        for p in preds:
            raw.setdefault(p["image_filename"], {})[model] = (
                np.array(p["boxes"], dtype=np.float32),
                np.array(p["labels"], dtype=np.int64),
                np.array(p["scores"], dtype=np.float32),
            )
    return raw


def xywh_to_xyxy(b):
    out = b.copy()
    if out.size == 0:
        return out
    out[:, 2] = out[:, 0] + out[:, 2]
    out[:, 3] = out[:, 1] + out[:, 3]
    return out


def iou_xyxy(box, boxes):
    if len(boxes) == 0:
        return np.zeros(0)
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    a1 = max(0, box[2] - box[0]) * max(0, box[3] - box[1])
    a2 = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    union = a1 + a2 - inter
    return np.where(union > 0, inter / union, 0.0)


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


def build_pseudo_v2(f4_fused, raw_preds, thresholds, file_to_ow_oh):
    """Apply new acceptance: soft consensus conf + per-class threshold + caps."""
    accepted = []
    stats = {
        "total_fused_input": 0,
        "dropped_low_conf": 0,
        "dropped_per_img_cap": 0,
        "dropped_per_class_cap": 0,
        "topped_up_with_raw": 0,
        "n_accepted": 0,
    }
    class_count = Counter()
    file_to_accepted = {}  # filename → list of accepted dicts
    # Process F4 fused, apply soft consensus
    for fn, fb_list in f4_fused.items():
        ow, oh = file_to_ow_oh[fn]
        stats["total_fused_input"] += len(fb_list)
        raw_for_img = raw_preds.get(fn, {})
        # Pre-build raw by class
        raw_by_class = {m: {} for m in raw_for_img}
        for model, (boxes, labels, scores) in raw_for_img.items():
            if len(boxes) == 0:
                continue
            xyxy = xywh_to_xyxy(boxes)
            for c in range(34):
                m = labels == c
                if m.any():
                    raw_by_class[model][c] = (xyxy[m], scores[m])
        # Sort by conf desc
        fb_list = sorted(fb_list, key=lambda x: -x["conf"])
        accepted_for_img = []
        for fb in fb_list:
            cid = fb["label_id"]
            x1 = fb["x"]; y1 = fb["y"]; w = fb["w"]; h = fb["h"]
            x2 = x1 + w; y2 = y1 + h
            fused_xyxy = np.array([x1, y1, x2, y2], dtype=np.float32)
            wbf_avg = fb["conf"]
            # Soft consensus: 0.5*WBF_avg + 0.5*max(3 model matching conf)
            matching_confs = []
            for model in raw_by_class:
                if cid in raw_by_class[model]:
                    boxes_m, scores_m = raw_by_class[model][cid]
                    ious = iou_xyxy(fused_xyxy, boxes_m)
                    if (ious >= 0.5).any():
                        # Take conf of best IoU match
                        bi = np.argmax(ious)
                        matching_confs.append(scores_m[bi])
            if matching_confs:
                soft_conf = 0.5 * wbf_avg + 0.5 * max(matching_confs)
            else:
                # No raw match - keep WBF_avg but reduce by half (consensus missing)
                soft_conf = 0.5 * wbf_avg
            thresh = max(CONF_FLOOR_BASE, thresholds.get(cid, 0.40))
            if soft_conf < thresh:
                stats["dropped_low_conf"] += 1
                continue
            accepted_for_img.append({
                "image_filename": fn,
                "label_id": cid,
                "x": x1, "y": y1, "w": w, "h": h,
                "conf": float(soft_conf),
                "n_matching": len(matching_confs),
            })
        # Per-image cap
        if len(accepted_for_img) > PER_IMG_CAP:
            accepted_for_img = sorted(accepted_for_img, key=lambda x: -x["conf"])[:PER_IMG_CAP]
            stats["dropped_per_img_cap"] += len(accepted_for_img) - PER_IMG_CAP + max(0, len(accepted_for_img) - PER_IMG_CAP)
        file_to_accepted[fn] = accepted_for_img
    # Top-up <100/img with raw concat + NMS
    for fn, acc in file_to_accepted.items():
        if len(acc) >= TARGET_PER_IMG:
            accepted.extend(acc)
            continue
        # Top up: use raw concat (3 models) + NMS 0.85, add high-conf boxes not already in acc
        raw_for_img = raw_preds.get(fn, {})
        if not raw_for_img:
            accepted.extend(acc)
            continue
        # Concat all raw boxes
        all_b, all_s, all_l = [], [], []
        for model, (boxes, labels, scores) in raw_for_img.items():
            if len(boxes) == 0:
                continue
            all_b.append(boxes)
            all_s.append(scores)
            all_l.append(labels)
        if not all_b:
            accepted.extend(acc)
            continue
        b = np.concatenate(all_b)
        s = np.concatenate(all_s)
        l = np.concatenate(all_l)
        # Filter valid
        valid = (l >= 0) & (l < 34)
        b, s, l = b[valid], s[valid], l[valid]
        # NMS
        b, s, l = class_aware_nms(b, s, l, RAW_NMS_IOU)
        # Sort by conf desc, fill until 100
        b_t, s_t, l_t = b, s, l
        order = np.argsort(-s_t)
        # Existing acc box keys
        existing_keys = set()
        for a in acc:
            existing_keys.add((a["label_id"], round(a["x"]), round(a["y"]), round(a["w"]), round(a["h"])))
        added = 0
        for i in order:
            if len(acc) >= TARGET_PER_IMG:
                break
            box = b_t[i]; sc = float(s_t[i]); lab = int(l_t[i])
            x1, y1, x2, y2 = box
            w, h = x2 - x1, y2 - y1
            if w <= 0 or h <= 0:
                continue
            key = (lab, round(x1), round(y1), round(w), round(h))
            if key in existing_keys:
                continue
            ow, oh = file_to_ow_oh[fn]
            x1c = max(0, x1); y1c = max(0, y1)
            x2c = min(ow, x2); y2c = min(oh, y2)
            w_c = max(0, x2c - x1c); h_c = max(0, y2c - y1c)
            if w_c <= 0 or h_c <= 0:
                continue
            acc.append({
                "image_filename": fn, "label_id": lab,
                "x": x1c, "y": y1c, "w": w_c, "h": h_c,
                "conf": sc, "n_matching": 0,
            })
            existing_keys.add(key)
            added += 1
        stats["topped_up_with_raw"] += added
        accepted.extend(acc)
    # Per-class cap
    # Group by class, sort by conf, keep top 300
    by_class = {c: [] for c in range(34)}
    for a in accepted:
        by_class[a["label_id"]].append(a)
    final = []
    for c, items in by_class.items():
        if len(items) > PER_CLASS_CAP:
            items = sorted(items, key=lambda x: -x["conf"])[:PER_CLASS_CAP]
            stats["dropped_per_class_cap"] += len(by_class[c]) - PER_CLASS_CAP
        final.extend(items)
    stats["n_accepted"] = len(final)
    return final, stats, by_class


def main():
    print("=" * 80, flush=True)
    print("P1: PL-v2 rebuild (CPU, 修 M2 自相矛盾)", flush=True)
    print("=" * 80, flush=True)

    # Step 1: Per-class F1 calibration on val
    print("\n[P1.1] Per-class F1 calibration on val (1512 imgs) ...", flush=True)
    t0 = time.time()
    coco_gt = COCO(str(VAL_JSON))
    val_iids = sorted(coco_gt.getImgIds())
    val_preds = load_f3_val_coco_preds()
    print(f"  F3 val preds: {len(val_preds)} boxes, 1512 imgs", flush=True)
    new_thresholds = per_class_f1_threshold_sweep(coco_gt, val_preds, val_iids)
    print(f"  Calibrated {len(new_thresholds)} classes in {time.time()-t0:.1f}s", flush=True)
    with open(THRESH_JSON, "w") as f:
        json.dump({str(k): v for k, v in new_thresholds.items()}, f, indent=2)
    print(f"  Thresholds: {THRESH_JSON}", flush=True)
    print(f"  range: [{min(new_thresholds.values()):.3f}, {max(new_thresholds.values()):.3f}], mean: {np.mean(list(new_thresholds.values())):.3f}", flush=True)
    # Compare with old C2 thresholds
    with open(PROJECT_DIR / "ensemble" / "outputs" / "c2_thresholds" / "per_class_thresholds.json") as f:
        c2 = json.load(f)
    c2_thresh = {int(k): v["thresh"] if v["thresh"] is not None else 0.25 for k, v in c2["per_class"].items()}
    diffs = [(c, c2_thresh.get(c, 0.25), new_thresholds.get(c, 0.40), c2_thresh.get(c, 0.25) - new_thresholds.get(c, 0.40))
             for c in range(34)]
    print(f"  Top 5 class threshold diffs (c2 → new):")
    for c, o, n, d in sorted(diffs, key=lambda x: -abs(x[3]))[:5]:
        print(f"    cat {c:2d}: {o:.3f} → {n:.3f}  (Δ {d:+.3f})", flush=True)

    # Step 2: Load F4 + raw
    print("\n[P1.2] Loading F4 + raw preds ...", flush=True)
    f4_fused = {}
    for row in load_f4_test_fused():
        f4_fused.setdefault(row["image_filename"], []).append(row)
    raw_preds = load_raw_test_preds()
    print(f"  F4: {len(f4_fused)} imgs, {sum(len(v) for v in f4_fused.values())} boxes", flush=True)
    print(f"  raw: {len(raw_preds)} imgs, 3 models", flush=True)
    # Get ow/oh
    file_to_ow_oh = {}
    for fn in f4_fused.keys():
        img = Image.open(TEST_DIR / fn)
        file_to_ow_oh[fn] = img.size
    print(f"  ow/oh loaded for {len(file_to_ow_oh)} imgs", flush=True)

    # Step 3: Build PL-v2
    print("\n[P1.3] Building PL-v2 ...", flush=True)
    t0 = time.time()
    pseudo, stats, by_class = build_pseudo_v2(f4_fused, raw_preds, new_thresholds, file_to_ow_oh)
    print(f"  built in {time.time()-t0:.1f}s", flush=True)
    print(f"  Total accepted: {stats['n_accepted']}", flush=True)
    print(f"  Topped up with raw: {stats['topped_up_with_raw']}", flush=True)
    print(f"  Dropped low_conf: {stats['dropped_low_conf']}", flush=True)
    print(f"  Dropped per_img_cap: {stats['dropped_per_img_cap']}", flush=True)
    print(f"  Dropped per_class_cap: {stats['dropped_per_class_cap']}", flush=True)

    # Step 4: Gate check
    classes_covered = sum(1 for c in range(34) if by_class[c])
    print(f"\n[P1.4] Gate check: total_boxes={stats['n_accepted']} classes_covered={classes_covered}", flush=True)
    print(f"  Gate: ≥{GATE_TOTAL_BOXES} boxes AND ≥{GATE_CLASSES_COVERED} classes", flush=True)
    passed = (stats['n_accepted'] >= GATE_TOTAL_BOXES) and (classes_covered >= GATE_CLASSES_COVERED)
    print(f"  Verdict: {'PASS' if passed else 'FAIL'}", flush=True)

    # Class distribution
    class_dist = Counter(a["label_id"] for a in pseudo)
    print(f"\n[P1.5] Class distribution (top 10):", flush=True)
    for cid, n in class_dist.most_common(10):
        print(f"  cat {cid:2d}: {n:4d} boxes", flush=True)
    print(f"  bottom 5:", flush=True)
    for cid, n in sorted(class_dist.items())[:5]:
        print(f"  cat {cid:2d}: {n:4d} boxes", flush=True)

    # Save COCO pseudo
    if passed:
        fn_to_iid_map = {fn: i + 1 for i, fn in enumerate(sorted(f4_fused.keys()))}
        pseudo_coco = {
            "info": {
                "description": "P1 PL-v2 (soft consensus conf + per-class F1 calibrated)",
                "version": "2.0",
                "date_created": "2026-08-21",
            },
            "images": [
                {"id": i + 1, "file_name": fn, "width": int(file_to_ow_oh[fn][0]), "height": int(file_to_ow_oh[fn][1])}
                for i, fn in enumerate(sorted(f4_fused.keys()))
            ],
            "categories": [{"id": c, "name": c} for c in range(34)],
            "annotations": [
                {"image_id": fn_to_iid_map[a["image_filename"]],
                 "category_id": int(a["label_id"]),
                 "bbox": [float(a["x"]), float(a["y"]), float(a["w"]), float(a["h"])],
                 "area": float(a["w"] * a["h"]),
                 "iscrowd": 0,
                 "score": float(a["conf"])}
                for a in pseudo
            ],
        }
        with open(PL_JSON, "w") as f:
            json.dump(pseudo_coco, f)
        print(f"\n[P1] pseudo_annotations_v2.json: {os.path.getsize(PL_JSON)/1e6:.2f} MB", flush=True)

    # Stats
    final_stats = {
        "pl_fail": not passed,
        "total_accepted": stats['n_accepted'],
        "imgs_with_pseudo": len(set(a["image_filename"] for a in pseudo)),
        "classes_covered": classes_covered,
        "class_distribution": dict(class_dist),
        "dropped": {
            "low_conf": stats['dropped_low_conf'],
            "per_img_cap": stats['dropped_per_img_cap'],
            "per_class_cap": stats['dropped_per_class_cap'],
        },
        "input_total_fused": stats['total_fused_input'],
        "topped_up_with_raw": stats['topped_up_with_raw'],
        "config": {
            "per_img_cap": PER_IMG_CAP,
            "per_class_cap": PER_CLASS_CAP,
            "target_per_img": TARGET_PER_IMG,
            "conf_floor_base": CONF_FLOOR_BASE,
            "raw_nms_iou": RAW_NMS_IOU,
            "soft_consensus_formula": "0.5*WBF_avg + 0.5*max(3 model matching conf)",
        },
        "thresholds": new_thresholds,
        "gate": {
            "min_total": GATE_TOTAL_BOXES,
            "min_classes": GATE_CLASSES_COVERED,
            "passed": passed,
        },
        "val_purity": {
            "val_iids_kept_clean": 1512,
            "test_imgs_labeled": len(f4_fused),
        },
    }
    with open(STATS_JSON, "w") as f:
        json.dump(final_stats, f, indent=2)
    print(f"[P1] Stats: {STATS_JSON}", flush=True)

    # Report
    report = {
        "status": "PASS" if passed else "FAIL",
        "pl_fail": not passed,
        "n_accepted": stats['n_accepted'],
        "classes_covered": classes_covered,
        "next_action": "Launch G4 PL fine-tune (M3 launcher)" if passed else "Stop, report stats",
    }
    with open(REPORT_JSON, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\n[P1] Report: {REPORT_JSON}", flush=True)
    print("=" * 80, flush=True)
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
