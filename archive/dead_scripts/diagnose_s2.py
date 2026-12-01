"""Diagnostic: compare Z2 vs infer_submit run_wbf paths step-by-step on cached images."""
import sys
import json
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import torch
import torchvision.ops as tvops
from pathlib import Path
from pycocotools.coco import COCO

PROJECT_DIR = Path(__file__).resolve().parent
CACHE_DIR = PROJECT_DIR / "ensemble" / "outputs" / "cache"

NMS_IOU = 0.85
WBF_IOU_THR = 0.85
WBF_SKIP_BOX_THR = 0.001
WBF_WEIGHTS = [2.0, 2.0, 1.0]

sys.path.insert(0, str(PROJECT_DIR))
from ensemble.scripts.wbf_sweeps.z2_3src_wbf import run_wbf_3src
from infer_submit import run_wbf3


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


def load_cache(cp):
    with open(CACHE_DIR / cp) as f:
        c = json.load(f)
    return {x["image_id"]: x for x in c}


def extract(image_id, per_model):
    dfine_raw = per_model[0].get(image_id, {"boxes": [], "scores": [], "labels": [], "ow": 1, "oh": 1})
    ecdet_raw = per_model[1].get(image_id, {"boxes": [], "scores": [], "labels": [], "ow": 1, "oh": 1})
    rfdetr_raw = per_model[2].get(image_id, {"boxes": [], "scores": [], "labels": [], "ow": 1, "oh": 1})
    ow, oh = dfine_raw.get("ow", 1), dfine_raw.get("oh", 1)

    def _arr(d):
        arr = np.array(d["boxes"], dtype=np.float32) if d["boxes"] else np.empty((0, 4))
        sc = np.array(d["scores"], dtype=np.float32) if d["scores"] else np.empty(0)
        lb = np.array(d["labels"], dtype=np.int64) if d["labels"] else np.empty(0, dtype=np.int64)
        return arr, sc, lb

    bd, sd, ld = _arr(dfine_raw)
    be, se, le = _arr(ecdet_raw)
    br, sr, lr = _arr(rfdetr_raw)

    bd, sd, ld = class_aware_nms(bd, sd, ld, NMS_IOU)
    be, se, le = class_aware_nms(be, se, le, NMS_IOU)
    br, sr, lr = class_aware_nms(br, sr, lr, NMS_IOU)

    return bd, sd, ld, be, se, le, br, sr, lr, ow, oh


def main():
    # Load caches
    print("[D] Loading caches...")
    c_dfine = load_cache("dfine_cache.json")
    c_ecdet = load_cache("ecdet_cache.json")
    c_rfdetr = load_cache("rfdetr_l_cache.json")
    per_model = [c_dfine, c_ecdet, c_rfdetr]

    # Get val image IDs
    gt_path = PROJECT_DIR / "data" / "splits" / "val.json"
    coco_gt = COCO(str(gt_path))
    IMAGE_IDS = sorted(coco_gt.getImgIds())[:50]

    total_z = 0
    total_i = 0
    diffs = []

    for idx, iid in enumerate(IMAGE_IDS):
        bd, sd, ld, be, se, le, br, sr, lr, ow, oh = extract(iid, per_model)

        # Run both paths
        fb_z, fs_z, fl_z = run_wbf_3src(
            bd, sd, ld, be, se, le, br, sr, lr,
            ow, oh, WBF_IOU_THR, WBF_WEIGHTS[0], WBF_WEIGHTS[1], WBF_WEIGHTS[2], 'avg',
        )
        fb_i, fs_i, fl_i = run_wbf3(bd, sd, ld, be, se, le, br, sr, lr, ow, oh)

        n_z = len(fb_z)
        n_i = len(fb_i)
        total_z += n_z
        total_i += n_i

        if n_z != n_i:
            diffs.append((iid, idx + 1, n_z, n_i))
            print(f"  DIFF img {iid} (#{idx+1}): Z2={n_z} infer_submit={n_i}")

        if idx % 10 == 9:
            print(f"  Processed {idx+1}/{len(IMAGE_IDS)} images...")

    match_rate = 0
    if max(total_z, total_i) > 0:
        # Compute exact match rate using IoU matching
        total_matched = 0
        for iid in IMAGE_IDS:
            bd, sd, ld, be, se, le, br, sr, lr, ow, oh = extract(iid, per_model)
            fb_z, fs_z, fl_z = run_wbf_3src(
                bd, sd, ld, be, se, le, br, sr, lr,
                ow, oh, WBF_IOU_THR, WBF_WEIGHTS[0], WBF_WEIGHTS[1], WBF_WEIGHTS[2], 'avg',
            )
            fb_i, fs_i, fl_i = run_wbf3(bd, sd, ld, be, se, le, br, sr, lr, ow, oh)

            nz = len(fb_z)
            ni = len(fb_i)
            if nz == 0 and ni == 0:
                matched = 0
            elif nz == 0 or ni == 0:
                matched = 0
            else:
                zt = torch.from_numpy(fb_z).float()
                it = torch.from_numpy(fb_i).float()
                iou_mat = tvops.box_iou(zt, it)
                label_match = fl_z[:, None] == fl_i[None, :]
                iou_masked = iou_mat.masked_fill(
                    torch.from_numpy(np.logical_not(label_match)), -1.0
                )
                best_per_z = iou_masked.max(dim=1).values
                matched = int((best_per_z >= 0.99).sum().item())
            total_matched += matched

        match_rate = total_matched / max(max(total_z, total_i), 1)

    print(f"\n{'='*50}")
    print(f"[D] RESULTS:")
    print(f"  Z2 total boxes:   {total_z}")
    print(f"  infer_submit total boxes: {total_i}")
    print(f"  Different counts: {len(diffs)} / {len(IMAGE_IDS)} images")
    if diffs:
        for iid, iidx, zc, ic in diffs[:10]:
            print(f"    img {iid}: Z2={zc} infer_submit={ic} ratio={ic/max(zc,1):.1f}x")
    print(f"  Match rate (IoU>0.99, same cls): {match_rate*100:.2f}%")
    print(f"  Gate (>99%): {'PASS' if match_rate > 0.99 else 'FAIL'}")


if __name__ == "__main__":
    main()
