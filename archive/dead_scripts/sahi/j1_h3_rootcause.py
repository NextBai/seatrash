"""J1 root-cause: H3 SAHI mAP 0.0052 災難性 bug 逐框診斷.

Strategy:
  1. Run 5 val images (15742, 15744, 15745, 15747, 15754) for D-FINE
  2. For each image:
     a. no-sliced inference: full image → wrapper.perform_inference
     b. SAHI sliced inference: 16 slices, per-class NMS 0.5
  3. Print first 10 boxes (xyxy, score, label) for both paths
  4. Find first divergence point
"""
import sys
import os
import io as _pwu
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
import torchvision.ops as tvops
from pathlib import Path
from PIL import Image
from pycocotools.coco import COCO

PROJECT_DIR = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_DIR))
sys.path.insert(0, str(PROJECT_DIR / "external" / "D-FINE"))

_orig_compile = torch.compile
torch.compile = lambda *a, **k: a[0] if a else None

from ensemble.scripts.sahi.dfine_wrapper import DFineSahiModel
from ensemble.scripts.sahi.sahi_skeleton import generate_slices, box_slice_to_original

VAL_JSON = PROJECT_DIR / "data" / "splits" / "val.json"
VAL_IMG_DIR = PROJECT_DIR / "data" / "MDImageNet" / "images"

TEST_IIDS = [15742, 15744, 15745, 15747, 15754]
DEVICE = torch.device("cuda")
SLICE_SIZE = 480
OVERLAP = 0.2
CONF_THR = 0.001


def no_sliced_inference(model, info):
    """Full-image no-sliced inference via raw_model + autocast (avoid wrapper dtype bug)."""
    img_path = VAL_IMG_DIR / info["file_name"]
    ow, oh = info["width"], info["height"]
    img = Image.open(img_path).convert("RGB")
    # Resize to 960 (D-FINE training size)
    img_resized = img.resize((960, 960), Image.BILINEAR)
    image_np = np.array(img_resized).astype(np.float32) / 255.0
    image_tensor = (
        torch.from_numpy(image_np).permute(2, 0, 1).unsqueeze(0)
        .to(DEVICE)
    )
    raw_model = model.model
    postprocessor = model.postprocessor
    target_sizes = torch.tensor([[ow, oh]], dtype=torch.int64, device=DEVICE)
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        outputs = raw_model(image_tensor)
        results = postprocessor(outputs, target_sizes)
    boxes = results[0]["boxes"].float().cpu().numpy()
    scores = results[0]["scores"].float().cpu().numpy()
    labels = results[0]["labels"].cpu().numpy()
    # Min/max fix
    if len(boxes) > 0:
        x1b, y1b, x2b, y2b = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
        boxes[:, 0] = np.minimum(x1b, x2b)
        boxes[:, 2] = np.maximum(x1b, x2b)
        boxes[:, 1] = np.minimum(y1b, y2b)
        boxes[:, 3] = np.maximum(y1b, y2b)
    return boxes, scores, labels


def sahi_inference(model, info, slice_size=SLICE_SIZE, overlap=OVERLAP):
    """SAHI sliced inference: each slice → postprocessor → map back to orig → NMS 0.5."""
    img_path = VAL_IMG_DIR / info["file_name"]
    ow, oh = info["width"], info["height"]
    img = Image.open(img_path).convert("RGB")
    slices, n_cols, n_rows = generate_slices(ow, oh, slice_size=slice_size, overlap_ratio=overlap)
    raw_model = model.model
    postprocessor = model.postprocessor
    target_sizes = torch.tensor([[ow, oh]], dtype=torch.int64, device=DEVICE)
    all_b, all_s, all_l = [], [], []
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for spec in slices:
            x1, y1 = int(spec.x_offset), int(spec.y_offset)
            x2 = x1 + int(spec.orig_w)
            y2 = y1 + int(spec.orig_h)
            crop = img.crop((x1, y1, x2, y2))
            crop_resized = crop.resize((960, 960), Image.BILINEAR)
            image_np = np.array(crop_resized).astype(np.float32) / 255.0
            image_tensor = torch.from_numpy(image_np).permute(2, 0, 1).unsqueeze(0).to(DEVICE)
            outputs = raw_model(image_tensor)
            results = postprocessor(outputs, target_sizes)
            boxes = results[0]["boxes"].float().cpu().numpy()
            scores = results[0]["scores"].float().cpu().numpy()
            labels = results[0]["labels"].cpu().numpy()
            # Map back via box_slice_to_original (defensive)
            # (postprocessor already used target_sizes=[ow, oh], so boxes in orig coords)
            all_b.append(boxes)
            all_s.append(scores)
            all_l.append(labels)
    if not all_b:
        return np.empty((0, 4)), np.empty(0), np.empty(0, dtype=np.int64)
    boxes = np.vstack(all_b)
    scores = np.concatenate(all_s)
    labels = np.concatenate(all_l)
    # Filter
    m = scores >= CONF_THR
    boxes, scores, labels = boxes[m], scores[m], labels[m]
    return boxes, scores, labels


def per_class_nms(boxes, scores, labels, iou_thr=0.5):
    if len(boxes) == 0:
        return boxes, scores, labels
    keep = tvops.batched_nms(
        torch.from_numpy(boxes).float(),
        torch.from_numpy(scores).float(),
        torch.from_numpy(labels).long(),
        iou_thr,
    )
    return boxes[keep], scores[keep], labels[keep]


def print_top10(name, boxes, scores, labels, gt_count_per_class=None):
    print(f"\n--- {name}: {len(boxes)} boxes (post-NMS) ---", flush=True)
    # Sort by score desc
    if len(scores) > 0:
        order = np.argsort(-scores)
        boxes_s = boxes[order]
        scores_s = scores[order]
        labels_s = labels[order]
    else:
        boxes_s, scores_s, labels_s = boxes, scores, labels
    for i in range(min(10, len(scores_s))):
        x1, y1, x2, y2 = boxes_s[i]
        w, h = x2 - x1, y2 - y1
        print(f"  [{i}] cat={int(labels_s[i])} score={scores_s[i]:.4f} "
              f"box=[{x1:.1f},{y1:.1f},{x2:.1f},{y2:.1f}] (w={w:.1f}, h={h:.1f})", flush=True)


def main():
    gt = COCO(str(VAL_JSON))
    print("[J1] Loading D-FINE wrapper...", flush=True)
    model = DFineSahiModel(
        model_path="models/dfine/weights/dfine_x_mdimg_epoch35_best.pth",
        category_names=[c["name"] for c in gt.loadCats(gt.getCatIds())],
        device="cuda",
    )
    print("[J1] model loaded", flush=True)

    for iid in TEST_IIDS:
        info = gt.loadImgs(iid)[0]
        ow, oh = info["width"], info["height"]
        ann_ids = gt.getAnnIds(imgIds=[iid])
        anns = gt.loadAnns(ann_ids)
        gt_boxes = [[a["bbox"][0], a["bbox"][1],
                     a["bbox"][0] + a["bbox"][2], a["bbox"][1] + a["bbox"][3]] for a in anns]
        gt_labels = [a["category_id"] for a in anns]
        print(f"\n========== IMG {iid}: {info['file_name']} ({ow}x{oh}, GT={len(gt_boxes)}) ==========", flush=True)
        print(f"  GT cats: {sorted(set(gt_labels))[:15]}", flush=True)

        # A) no-sliced (wrapper)
        b1, s1, l1 = no_sliced_inference(model, info)
        b1, s1, l1 = per_class_nms(b1, s1, l1, 0.5)
        print(f"\n  [A] no-sliced: {len(b1)} post-NMS, score min={s1.min() if len(s1) else 'NA'} max={s1.max() if len(s1) else 'NA'}", flush=True)
        print_top10("A no-sliced", b1, s1, l1)

        # B) SAHI sliced (raw postprocessor direct, no remap, no NMS 0.5)
        b2_raw, s2_raw, l2_raw = sahi_inference(model, info)
        b2_nms, s2_nms, l2_nms = per_class_nms(b2_raw, s2_raw, l2_raw, 0.5)
        print(f"\n  [B] SAHI: pre-NMS {len(b2_raw)}, post-NMS 0.5: {len(b2_nms)}", flush=True)
        print(f"      score min={s2_raw.min() if len(s2_raw) else 'NA'} max={s2_raw.max() if len(s2_raw) else 'NA'}", flush=True)
        print_top10("B SAHI post-NMS 0.5", b2_nms, s2_nms, l2_nms)

        # Direct comparison: no-sliced boxes with score > 0.1 (high conf) vs SAHI
        if len(s1) > 0:
            m_high = s1 >= 0.1
            if m_high.any():
                print(f"\n  [A-high] no-sliced conf>=0.1: {m_high.sum()} boxes, first 5:", flush=True)
                hb = b1[m_high]
                hs = s1[m_high]
                hl = l1[m_high]
                order = np.argsort(-hs)
                for i in order[:5]:
                    print(f"      cat={int(hl[i])} score={hs[i]:.4f} box=[{hb[i][0]:.1f},{hb[i][1]:.1f},{hb[i][2]:.1f},{hb[i][3]:.1f}]", flush=True)


if __name__ == "__main__":
    main()
