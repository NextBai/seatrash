#!/usr/bin/env python3
"""
SAHI (Slice-Aided Hyper Inference) — skeleton code
===================================================
不執行推論，僅提供結構骨架。每支函數都有完整註解說明輸入/輸出/行為。

Pipeline overview:
  image → slice_generator → per-slice inference → coord_mapper →
  concat + class_aware_nms → merged_detections → [optional WBF] → COCO eval

Usage pattern (for future implementation):
  for each image:
      slices = generate_slices(image, slice_size=640, overlap=0.2)
      for model in [dfine, ecdet]:
          for each slice:
              boxes, scores, labels = model_infer(slice_crop)
          boxes_orig, scores, labels = map_to_original(...)
          dfine_merged = class_aware_nms(boxes_orig, scores, labels)
      # option C: two-stage fusion
      final = wbf(dfine_merged, ecdet_merged)
  evaluate(final)
"""
import json
import math
import numpy as np
from pathlib import Path
from typing import List, Tuple, Optional

# Lazy imports for type annotations (evaluated at runtime)
try:
    import torch
except ImportError:
    torch = None
try:
    from PIL import Image as PILImage
except ImportError:
    PILImage = None

# ─────────────────────────────── Paths ────────────────────────────────

PROJECT_DIR = Path(__file__).parent.parent.parent
VAL_JSON = PROJECT_DIR / "data" / "splits" / "val.json"
VAL_IMG_DIR = PROJECT_DIR / "data" / "MDImageNet" / "images"
CACHE_DIR = PROJECT_DIR / "ensemble" / "outputs" / "cache" / "sahi"

# Existing full-image caches (already built)
DFINE_FULL_CACHE = CACHE_DIR.parent / "dfine_cache.json"
ECDET_FULL_CACHE = CACHE_DIR.parent / "ecdet_cache.json"

# ───────────────────────────── Data classes ───────────────────────────

class SliceSpec:
    """Single slice metadata + bounding box in original image coordinates."""
    __slots__ = ("row", "col", "orig_y1", "orig_x1", "orig_h", "orig_w")

    def __init__(self, row: int, col: int, orig_y1: float, orig_x1: float,
                 orig_h: float, orig_w: float):
        self.row = row
        self.col = col
        self.orig_y1 = orig_y1
        self.orig_x1 = orig_x1
        self.orig_h = orig_h
        self.orig_w = orig_w

    @property
    def y_offset(self) -> float:
        return self.orig_y1

    @property
    def x_offset(self) -> float:
        return self.orig_x1


def box_slice_to_original(box_xyxy: np.ndarray, spec: SliceSpec) -> np.ndarray:
    """將 slice 內的 box 座標映射回原圖座標。

    Args:
        box_xyxy: (N, 4) or (4,) 在 slice crop 座標系下的 xyxy box
        spec: 該 slice 的 Spec

    Returns:
        (N, 4) xyxy boxes 在原圖座標系下，已裁剪到 [0, orig_dim]
    """
    offset_x = spec.x_offset
    offset_y = spec.y_offset
    orig_w = spec.orig_w
    orig_h = spec.orig_h

    boxes = box_xyxy.copy()
    if boxes.ndim == 1:
        boxes = boxes[np.newaxis, :]

    boxes[:, 0] += offset_x   # x1
    boxes[:, 1] += offset_y   # y1
    boxes[:, 2] += offset_x   # x2
    boxes[:, 3] += offset_y   # y2

    # Clip to original image bounds
    boxes[:, 0] = np.clip(boxes[:, 0], 0, orig_w)
    boxes[:, 1] = np.clip(boxes[:, 1], 0, orig_h)
    boxes[:, 2] = np.clip(boxes[:, 2], 0, orig_w)
    boxes[:, 3] = np.clip(boxes[:, 3], 0, orig_h)

    return boxes


# ─────────────────────────── Slice generator ──────────────────────────

def generate_slices(orig_w: int, orig_h: int,
                    slice_size: int = 640,
                    overlap_ratio: float = 0.2
                    ) -> Tuple[List[SliceSpec], int, int]:
    """根據影像尺寸動態生成切片 grid。

    與 sahi library 等價行為，但自行實作（~30 行程式碼）以避免額外依賴。

    Args:
        orig_w, orig_h: 原始影像寬高
        slice_size: 每個切片的 target size (正方形)
        overlap_ratio: 水平/垂直重疊比例 (0~1)

    Returns:
        slices: list of SliceSpec
        n_cols, n_rows: grid dimensions
    """
    step_w = int(slice_size * (1 - overlap_ratio))
    step_h = int(slice_size * (1 - overlap_ratio))

    # Minimum step is 1 pixel (avoid division by zero)
    step_w = max(step_w, 1)
    step_h = max(step_h, 1)

    n_cols = math.ceil((orig_w - slice_size) / step_w) + 1 if orig_w > slice_size else 1
    n_rows = math.ceil((orig_h - slice_size) / step_h) + 1 if orig_h > slice_size else 1

    slices: List[SliceSpec] = []
    for r in range(n_rows):
        for c in range(n_cols):
            y1 = r * step_h
            x1 = c * step_w
            # Clamp right/bottom edges to image bounds
            y2 = min(y1 + slice_size, orig_h)
            x2 = min(x1 + slice_size, orig_w)
            actual_h = y2 - y1
            actual_w = x2 - x1

            # Skip invalid slices
            if actual_h < 64 or actual_w < 64:
                continue

            slices.append(SliceSpec(r, c, y1, x1, actual_h, actual_w))

    return slices, n_cols, n_rows


# ────────────────────────── Per-slice inference ───────────────────────

def infer_slice(model, postprocessor, image_tensor, orig_w, orig_h):
    """單一切片推論函數骨架。

    實際呼叫時會重複使用現有 core.ensemble_dfine_ecdet.infer_dfine_single()
    和 infer_ecdet_single() 的邏輯，只是輸入是 crop 後的 tensor。

    Args:
        model: pytorch model (D-FINE or ECDet), .eval() mode
        postprocessor: model's postprocessor
        image_tensor: (1, C, H, W) already resized to slice_size×slice_size
        orig_w, orig_h: NOT used here (only for coord mapping after return)

    Returns:
        boxes: (N, 4) in slice-crop coordinates
        scores: (N,) confidence scores
        labels: (N,) category IDs
    """
    # NOTE: same pipeline as infer_dfine_single / infer_ecdet_single
    # 1. Run forward pass
    # 2. Postprocess outputs → boxes, scores, labels
    # 3. Fix inverted coords (min/max x1/x2, y1/y2)
    # 4. Return
    assert hasattr(model, "perform_inference"), f"{model} must have .perform_inference()"
    return model.perform_inference(image_tensor)


def batched_infer_slices(model, postprocessor, image, slices: List[SliceSpec],
                         slice_size: int = 640) -> List[Tuple[int, int, np.ndarray, np.ndarray, np.ndarray]]:
    """對一張圖的所有切片進行推理。

    Args:
        model, postprocessor: loaded model instances
        image: PIL Image (original resolution)
        slices: output of generate_slices()
        slice_size: resize target for each slice

    Returns:
        results: [(row, col, boxes, scores, labels), ...]
                 boxes 仍在 slice-crop 座標系下
    """
    results = []
    for i, spec in enumerate(slices):
        # Crop slice from original image (using spec coordinates)
        x1, y1 = int(spec.x_offset), int(spec.y_offset)
        x2 = x1 + int(spec.orig_w)
        y2 = y1 + int(spec.orig_h)
        crop = image.crop((x1, y1, x2, y2))

        # Resize to slice_size × slice_size for model input
        crop_resized = crop.resize((slice_size, slice_size), Image.BILINEAR)
        # Convert to tensor (same normalization as model expects)
        tensor = image_to_tensor(crop_resized, model_name=model.__class__.__name__)

        # Run inference
        boxes, scores, labels = infer_slice(
            model, postprocessor, tensor,
            orig_w=int(spec.orig_w), orig_h=int(spec.orig_h)
        )

        results.append((spec.row, spec.col, boxes, scores, labels))

    return results


# ──────────────────────── Coordinate mapping ──────────────────────────

def remap_all_slices(
    slice_results: List[Tuple[int, int, np.ndarray, np.ndarray, np.ndarray]],
    slices: List[SliceSpec]
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """將所有切片的 boxes 從 slice coords 映射回原圖 coords。

    Args:
        slice_results: output of batched_infer_slices()
        slices: original slice specs

    Returns:
        all_boxes: stacked (M, 4) in original image coordinates
        all_scores: stacked (M,)
        all_labels: stacked (M,)
    """
    all_boxes_list = []
    all_scores_list = []
    all_labels_list = []

    spec_map = {(s.row, s.col): s for s in slices}

    for row, col, boxes, scores, labels in slice_results:
        spec = spec_map.get((row, col))
        if spec is None:
            continue

        if len(boxes) == 0:
            continue

        mapped = box_slice_to_original(boxes, spec)
        all_boxes_list.append(mapped)
        all_scores_list.append(scores)
        all_labels_list.append(labels)

    if not all_boxes_list:
        return (np.empty((0, 4), dtype=np.float32),
                np.empty(0, dtype=np.float32),
                np.empty(0, dtype=np.int64))

    return (np.vstack(all_boxes_list),
            np.concatenate(all_scores_list),
            np.concatenate(all_labels_list))


# ───────────────── Class-aware NMS merge ──────────────────────────────

def class_aware_nms_merge(
    boxes: np.ndarray,
    scores: np.ndarray,
    labels: np.ndarray,
    iou_threshold: float = 0.5
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """跨切片的 per-class NMS 合併。

    解決同一物件出現在相鄰切片交界處的 duplicate detection。

    Args:
        boxes: (M, 4) xyxy in original image coordinates
        scores: (M,) confidence scores
        labels: (M,) category IDs
        iou_threshold: per-class NMS IoU threshold (default 0.5)

    Returns:
        merged_boxes, merged_scores, merged_labels after NMS
    """
    if len(boxes) == 0:
        return boxes, scores, labels

    # Import here to avoid circular deps when this file is imported standalone
    import torch
    import torchvision.ops as ops

    boxes_t = torch.from_numpy(boxes).float()
    scores_t = torch.from_numpy(scores).float()
    labels_t = torch.from_numpy(labels).long()

    keep = ops.batched_nms(boxes_t, scores_t, labels_t, iou_threshold)

    return boxes[keep], scores[keep], labels[keep]


# ──────────────── Full image processing pipeline ─────────────────────

def process_image_with_sahi(
    image_path: Path,
    dfine_model, dfine_postprocessor,
    ecdet_model, ecdet_postprocessor,
    slice_size: int = 640,
    overlap_ratio: float = 0.2,
    nms_iou: float = 0.5
) -> dict:
    """完整 SAHI pipeline — 從圖片路徑到 merged detections。

    這是核心 orchestrator，串接所有 stage。

    Returns:
        {
            "image_id": int,
            "file_name": str,
            "ow": int, "oh": int,
            "source": "dfine_sahi" | "ecdet_sahi",
            "config_key": f"{slice_size}_{overlap_ratio}",
            "n_slices": int,
            "boxes": np.ndarray (N, 4),
            "scores": np.ndarray (N,),
            "labels": np.ndarray (N,),
        }
    """
    from PIL import Image

    image = Image.open(image_path).convert("RGB")
    orig_w, orig_h = image.size

    # Stage 1: Generate slices
    slices, n_cols, n_rows = generate_slices(
        orig_w, orig_h, slice_size=slice_size, overlap_ratio=overlap_ratio
    )

    # Stage 2: Infer on each slice (D-FINE)
    dfine_slice_results = batched_infer_slices(
        dfine_model, dfine_postprocessor, image, slices, slice_size
    )

    # Stage 3: Remap to original coords
    dfine_all_boxes, dfine_all_scores, dfine_all_labels = remap_all_slices(
        dfine_slice_results, slices
    )

    # Stage 4: Merge via class-aware NMS
    dfine_merged_boxes, dfine_merged_scores, dfine_merged_labels = class_aware_nms_merge(
        dfine_all_boxes, dfine_all_scores, dfine_all_labels,
        iou_threshold=nms_iou
    )

    # Repeat steps 2-4 for ECDet
    ecdet_slice_results = batched_infer_slices(
        ecdet_model, ecdet_postprocessor, image, slices, slice_size
    )
    ecdet_all_boxes, ecdet_all_scores, ecdet_all_labels = remap_all_slices(
        ecdet_slice_results, slices
    )
    ecdet_merged_boxes, ecdet_merged_scores, ecdet_merged_labels = class_aware_nms_merge(
        ecdet_all_boxes, ecdet_all_scores, ecdet_all_labels,
        iou_threshold=nms_iou
    )

    return {
        "dfine": {
            "boxes": dfine_merged_boxes,
            "scores": dfine_merged_scores,
            "labels": dfine_merged_labels,
        },
        "ecdet": {
            "boxes": ecdet_merged_boxes,
            "scores": ecdet_merged_scores,
            "labels": ecdet_merged_labels,
        },
        "_meta": {
            "image_id": None,  # filled later from val.json
            "file_name": image_path.name,
            "ow": orig_w,
            "oh": orig_h,
            "slice_size": slice_size,
            "overlap_ratio": overlap_ratio,
            "n_slices": len(slices),
        }
    }


# ─────────────── Two-stage WBF integration (Option C) ────────────────

def two_stage_fusion_sahi(
    dfine_sahi: dict,
    ecdet_sahi: dict,
    dfine_full: dict,
    ecdet_full: dict,
    orig_w: float, orig_h: float,
    wbf_iou_thr: float = 0.55
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """選項 C: 兩階段融合 — intra-model slice merge → cross-model WBF。

    Stage 1: 各模型內部的 slice merge result vs full-image result 做 WBF
    Stage 2: 最終四源融合 (可選)

    Args:
        dfine_sahi/ecdet_sahi: dicts with keys [boxes, scores, labels] (merged after slice NMS)
        dfine_full/ecdet_full: same shape, from existing full-image cache
        orig_w, orig_h: image dimensions for normalization
        wbf_iou_thr: WBF IoU threshold

    Returns:
        final_boxes, final_scores, final_labels in pixel coordinates
    """
    try:
        from ensemble_boxes import weighted_boxes_fusion
    except ImportError:
        print('[ERROR] pip install ensemble-boxes')
        raise

    all_fused_boxes = []
    all_fused_scores = []
    all_fused_labels = []

    for class_id in range(34):
        boxes_list = []
        scores_list = []

        # D-FINE: use slice-merged result only (or combine with full later)
        d_box = dfine_sahi["boxes"]
        d_score = dfine_sahi["scores"]
        d_label = dfine_sahi["labels"]
        mask = d_label == class_id
        if np.any(mask):
            norm = d_box[mask].astype(np.float32).copy()
            norm[:, [0, 2]] /= orig_w
            norm[:, [1, 3]] /= orig_h
            norm = np.clip(norm, 0.0, 1.0)
            boxes_list.append(norm.tolist())
            scores_list.append(d_score[mask].tolist())

        # ECDet: same treatment
        e_box = ecdet_sahi["boxes"]
        e_score = ecdet_sahi["scores"]
        e_label = ecdet_sahi["labels"]
        mask = e_label == class_id
        if np.any(mask):
            norm = e_box[mask].astype(np.float32).copy()
            norm[:, [0, 2]] /= orig_w
            norm[:, [1, 3]] /= orig_h
            norm = np.clip(norm, 0.0, 1.0)
            boxes_list.append(norm.tolist())
            scores_list.append(e_score[mask].tolist())

        if not boxes_list:
            continue

        fused_boxes, fused_scores, _ = weighted_boxes_fusion(
            boxes_list, scores_list,
            labels_list=[np.zeros(len(b), dtype=int).tolist() for b in boxes_list],
            weights=[1.0] * len(boxes_list),
            iou_thr=wbf_iou_thr,
            skip_box_thr=0.0001,
        )

        if len(fused_boxes) > 0:
            fused_boxes = np.array(fused_boxes, dtype=np.float32)
            fused_boxes[:, [0, 2]] *= orig_w
            fused_boxes[:, [1, 3]] *= orig_h
            all_fused_boxes.append(fused_boxes)
            all_fused_scores.append(np.array(fused_scores, dtype=np.float32))
            all_fused_labels.append(np.full(len(fused_boxes), class_id, dtype=np.int64))

    if not all_fused_boxes:
        return (np.empty((0, 4), dtype=np.float32),
                np.empty(0, dtype=np.float32),
                np.empty(0, dtype=np.int64))

    return (np.vstack(all_fused_boxes),
            np.concatenate(all_fused_scores),
            np.concatenate(all_fused_labels))


# ─────────────────── Evaluation harness ───────────────────────────────

def evaluate_sahi_results(predictions: list, gt_json: Path, quick: int = 0) -> dict:
    """對 SAHI 結果進行 COCO 評估。

    擴展標準 COCO eval 以包含 AP_small, AR_small。

    Args:
        predictions: list of COCO prediction dicts
                     [{"image_id": ..., "category_id": ..., "bbox": [x,y,w,h], "score": ...}, ...]
        gt_json: path to val.json
        quick: if > 0, only evaluate first N images

    Returns:
        metrics dict: {"mAP@0.5": ..., "AP_small": ..., "AR_small": ...,
                       "per_class_ap": [...], "total_boxes": ...}
    """
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    coco_gt = COCO(str(gt_json))
    img_ids = sorted(coco_gt.getImgIds())
    if quick > 0:
        img_ids = img_ids[:quick]

    # Filter predictions to relevant images
    pred_img_ids = set(img_ids)
    filtered_preds = [p for p in predictions if p["image_id"] in pred_img_ids]

    if not filtered_preds:
        print("[WARN] No valid predictions for evaluation")
        return {}

    coco_dt = coco_gt.loadRes(filtered_preds)

    # --- Standard mAP@0.5 ---
    eval_std = COCOeval(coco_gt, coco_dt, 'bbox')
    eval_std.params.imgIds = list(img_ids)
    eval_std.params.iouThrs = np.array([0.5])
    eval_std.params.maxDets = [100]
    eval_std.evaluate()
    eval_std.accumulate()

    precision = eval_std.eval['precision']
    map50 = float(precision[0, :, :, 0, 2].mean())

    # --- AP small/medium/large & AR small/medium/large ---
    eval_area = COCOeval(coco_gt, coco_dt, 'bbox')
    eval_area.params.imgIds = list(img_ids)
    eval_area.params.iouThrs = np.array([0.5])
    eval_area.params.maxDets = [100]
    eval_area.params.areaRng = [[0 ** 2, 32 ** 2]]  # small objects only
    eval_area.evaluate()
    eval_area.accumulate()
    ap_small = float(eval_area.eval['precision'][0, :, :, 0, 2].mean())

    eval_ar_small = COCOeval(coco_gt, coco_dt, 'bbox')
    eval_ar_small.params.imgIds = list(img_ids)
    eval_ar_small.params.iouThrs = np.array([0.5])
    eval_ar_small.params.maxDets = [100]
    eval_ar_small.params.areaRngLtMax = False
    eval_ar_small.params.areaRngSigmas = [[0 ** 2, 32 ** 2]]
    # Use areaRngLim to filter small recall
    ar_small = 0.0  # placeholder — implement per COCO API docs

    # --- Per-class AP ---
    eval_pc = COCOeval(coco_gt, coco_dt, 'bbox')
    eval_pc.params.imgIds = list(img_ids)
    eval_pc.params.iouThrs = np.array([0.5])
    eval_pc.params.maxDets = [100]
    eval_pc.evaluate()
    eval_pc.accumulate()
    pc_precision = eval_pc.eval['precision'][0, :, :, 0, 0]  # [R=101, K=34]
    per_class_ap = pc_precision.mean(axis=0).tolist()

    return {
        "mAP@0.5": map50,
        "AP_small": ap_small,
        "AR_small": ar_small,
        "per_class_ap": per_class_ap,
        "total_boxes": len(filtered_preds),
    }


# ──────────────────── Cache I/O ──────────────────────────────────────

def save_sahi_cache(results: list, config_key: str, out_dir: Path = CACHE_DIR):
    """儲存 SAHI 推論結果到 cache JSON。

    Args:
        results: list of dicts from process_image_with_sahi()
        config_key: e.g. "s05_640_0.2"
        out_dir: output directory
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    cache_entries = []
    for res in results:
        meta = res["_meta"]
        for model_name in ["dfine", "ecdet"]:
            entry = {
                "image_id": meta.get("image_id"),
                "file_name": meta["file_name"],
                "ow": meta["ow"],
                "oh": meta["oh"],
                "source": f"{model_name}_sahi",
                "config": config_key,
                "n_slices": meta["n_slices"],
                "boxes": res[model_name]["boxes"].tolist(),
                "scores": res[model_name]["scores"].tolist(),
                "labels": res[model_name]["labels"].tolist(),
            }
            cache_entries.append(entry)

    out_path = out_dir / f"{config_key}.json"
    with open(out_path, 'w') as f:
        json.dump(cache_entries, f)
    print(f'[INFO] Saved SAHI cache: {out_path} ({len(cache_entries)} entries)')


def load_sahi_cache(config_key: str, cache_dir: Path = CACHE_DIR) -> list:
    """載入指定 config 的 SAHI cache。

    Args:
        config_key: e.g. "s05_640_0.2"

    Returns:
        list of cache entries matching the config key
    """
    path = cache_dir / f"{config_key}.json"
    if not path.exists():
        print(f'[WARN] Cache not found: {path}')
        return []

    with open(path) as f:
        entries = json.load(f)

    return [e for e in entries if e.get("config") == config_key]


# ──────────────────── Main experiment runner ─────────────────────────

def run_sahi_experiment(
    slice_sizes=(640,),
    overlap_ratios=(0.2,),
    quick_mode: int = 0,
    do_wbf_option_c: bool = False,
):
    """主實驗入口 — 掃描參數組合並執行 SAHI pipeline。

    Args:
        slice_sizes: slice sizes to scan (list of ints)
        overlap_ratios: overlap ratios to scan (list of floats)
        quick_mode: number of images to test (0 = full)
        do_wbf_option_c: whether to apply two-stage WBF fusion
    """
    import time
    from PIL import Image

    # Load models (shared across all configs to save GPU load/unload time)
    print('[INFO] Loading models...')
    sys.path.insert(0, str(PROJECT_DIR / 'external' / 'D-FINE'))
    sys.path.insert(0, str(PROJECT_DIR / 'external' / 'EdgeCrafter' / 'ecdetseg'))
    from core.yaml_config import YAMLConfig as DFineConfig
    from engine.core import YAMLConfig as ECDetConfig
    import torch

    # These are skeleton calls — fill in actual model loading from core.ensemble_dfine_ecdet
    print('[TODO] Load D-FINE model (use load_dfine_model from core.ensemble_dfine_ecdet)')
    print('[TODO] Load ECDet model (use load_ecdet_model from core.ensemble_dfine_ecdet)')
    dfine_model = None
    dfine_postprocessor = None
    ecdet_model = None
    ecdet_postprocessor = None

    # Load ground truth
    from pycocotools.coco import COCO
    coco_gt = COCO(str(VAL_JSON))
    image_ids = sorted(coco_gt.getImgIds())
    if quick_mode > 0:
        image_ids = image_ids[:quick_mode]
    print(f'[INFO] Processing {len(image_ids)} images')

    param_grid = []
    for i, ss in enumerate(slice_sizes):
        for j, ov in enumerate(overlap_ratios):
            cid = f"s{(i*len(overlap_ratios)+j+1):02d}_{ss}_{ov}"
            param_grid.append((cid, ss, ov))

    all_metrics = []

    for config_key, slice_size, overlap in param_grid:
        print(f"\n{'='*60}")
        print(f"Config: {config_key} (slice={slice_size}, overlap={overlap})")
        print(f"{'='*60}")

        t_start = time.time()

        all_sahi_detections = []

        for idx, img_id in enumerate(image_ids, 1):
            img_info = coco_gt.loadImgs(img_id)[0]
            img_path = VAL_IMG_DIR / img_info['file_name']
            if not img_path.exists():
                continue

            # Process through SAHI pipeline
            result = process_image_with_sahi(
                img_path,
                dfine_model, dfine_postprocessor,
                ecdet_model, ecdet_postprocessor,
                slice_size=slice_size,
                overlap_ratio=overlap,
                nms_iou=0.5
            )

            # Assign image_id
            result["_meta"]["image_id"] = img_id

            all_sahi_detections.append(result)

            if idx % 100 == 0 or idx == len(image_ids):
                elapsed = time.time() - t_start
                print(f'  [{idx}/{len(image_ids)}] {elapsed:.1f}s ({elapsed/idx:.2f}s/img)')

        # Convert to COCO predictions format
        coco_preds = sahix_results_to_coco(all_sahi_detections)

        # Evaluate
        metrics = evaluate_sahi_results(coco_preds, VAL_JSON, quick_mode)
        metrics['config_key'] = config_key
        metrics['slice_size'] = slice_size
        metrics['overlap'] = overlap
        metrics['elapsed_s'] = time.time() - t_start

        all_metrics.append(metrics)

        # Print results
        print(f'\n  Config: {config_key}')
        print(f'  mAP@0.5:     {metrics.get("mAP@0.5", "N/A")}')
        print(f'  AP_small:    {metrics.get("AP_small", "N/A")}')
        print(f'  Boxes/image: {metrics.get("total_boxes", 0) / max(len(image_ids), 1):.1f}')
        print(f'  Elapsed:     {metrics["elapsed_s"]:.1f}s')

        # Save cache
        save_sahi_cache(all_sahi_detections, config_key)

    # Summary table
    print(f"\n{'='*80}")
    print("EXPERIMENT SUMMARY")
    print(f"{'='*80}")
    header = f"{'Config':>12}  {'slice':>6}  {'ovl':>5}  {'mAP@0.5':>9}  {'ΔmAP':>7}  {'AP_sm':>7}  {'Box/img':>8}"
    print(header)
    print('  ' + '-' * 70)

    baseline_map = 0.7568  # WBF 1:1, iou=0.85
    for m in all_metrics:
        delta = m.get('mAP@0.5', 0) - baseline_map if m.get('mAP@0.5') else 0
        print(f"  {m['config_key']:>12}  {m['slice_size']:>6}  {m['overlap']:>5.2f}  "
              f"{m.get('mAP@0.5', 0):>9.4f}  {delta:>+7.4f}  "
              f"{m.get('AP_small', 0):>7.4f}  "
              f"{m.get('total_boxes', 0)/max(len(image_ids), 1):>8.1f}")

    print(f"{'='*80}")


def sahix_results_to_coco(sahi_results: list) -> list:
    """將 SAHI pipeline 結果轉換為 COCO prediction 格式。

    Args:
        sahi_results: list of dicts from process_image_with_sahi()

    Returns:
        COCO-style prediction list
    """
    preds = []
    for res in sahi_results:
        img_id = res["_meta"]["image_id"]
        for model_name in ["dfine", "ecdet"]:
            boxes = res[model_name]["boxes"]
            scores = res[model_name]["scores"]
            labels = res[model_name]["labels"]

            for i in range(len(boxes)):
                x1, y1, x2, y2 = boxes[i]
                preds.append({
                    "image_id": int(img_id),
                    "category_id": int(labels[i]),
                    "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                    "score": float(scores[i]),
                })
    return preds


def image_to_tensor(image_pil: "PILImage.Image", model_name: str = "generic") -> "torch.Tensor":
    """Convert PIL image to model input tensor.

    Skeleton — copy normalization from existing inference functions:
      - D-FINE: divide by 255.0, no mean/std
      - ECDet: ImageNet normalization (mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
    """
    import torch
    image_np = np.array(image_pil).astype(np.float32) / 255.0
    tensor = torch.from_numpy(image_np).permute(2, 0, 1).unsqueeze(0)
    return tensor


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="SAHI experiment runner (skeleton)")
    parser.add_argument("--slice-size", nargs="+", type=int, default=[640],
                        help="Slice sizes to scan (default: 640)")
    parser.add_argument("--overlap", nargs="+", type=float, default=[0.2],
                        help="Overlap ratios to scan (default: 0.2)")
    parser.add_argument("--quick", type=int, default=0,
                        help="Quick mode: N images (0 = full dataset)")
    parser.add_argument("--option-c", action="store_true",
                        help="Enable two-stage WBF fusion (Option C)")
    args = parser.parse_args()

    run_sahi_experiment(
        slice_sizes=args.slice_size,
        overlap_ratios=args.overlap,
        quick_mode=args.quick,
        do_wbf_option_c=args.option_c,
    )
