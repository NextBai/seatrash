#!/usr/bin/env python3
"""
Two-model ensemble: D-FINE + ECDet-X (both single-view 960×960)
Two-stage fusion: D-FINE per-class NMS → WBF with ECDet
Minimal config for baseline validation
"""
import sys
import time
import json
import numpy as np
import torch
from pathlib import Path
from PIL import Image
from typing import List, Tuple
import torchvision.ops as ops

# D-FINE imports
PROJECT_DIR = Path(__file__).resolve().parent.parent.parent.parent  # NOTE: scripts/core -> ... -> SeaTrash/
sys.path.insert(0, str(PROJECT_DIR / 'external' / 'D-FINE'))
import src
from src.core.yaml_config import YAMLConfig as DFineConfig

# ECDet imports
sys.path.insert(0, str(PROJECT_DIR / 'external' / 'EdgeCrafter' / 'ecdetseg'))
from engine.core import YAMLConfig as ECDetConfig

from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

try:
    from ensemble_boxes import weighted_boxes_fusion
except ImportError:
    print('[ERROR] pip install ensemble-boxes')
    sys.exit(1)

# Paths
DFINE_WEIGHTS = PROJECT_DIR / "models" / "dfine" / "weights" / "dfine_x_mdimg_epoch35_best.pth"
DFINE_CONFIG = PROJECT_DIR / "external" / "D-FINE" / "configs" / "dfine" / "custom" / "objects365" / "dfine_hgnetv2_x_mdimg.yml"

ECDET_WEIGHTS = PROJECT_DIR / "models" / "ecdet" / "weights" / "ecdet_x_mdimg_best.pth"
ECDET_CONFIG = PROJECT_DIR / "external" / "EdgeCrafter" / "ecdetseg" / "configs" / "ecdet" / "ecdet_x_mdimg.yml"

VAL_DIR = PROJECT_DIR / "data" / "splits" / "images" / "val"
VAL_JSON = PROJECT_DIR / "data" / "splits" / "val.json"

DEVICE = torch.device('cuda')
INFER_SIZE = 960  # 恢復 960 (D-FINE anchors 訓練於此解析度)
DEBUG = False

# Two-stage fusion params
DFINE_NMS_IOU = 0.6  # Stage 1: per-class NMS on D-FINE
WBF_IOU_THR = 0.55   # Stage 2: WBF between models
WBF_SKIP_BOX_THR = 0.0001
WBF_WEIGHTS = [1.0, 1.0]  # [D-FINE, ECDet]

# ============ D-FINE ============

def load_dfine_model():
    """Load D-FINE model with EMA weights"""
    torch.set_float32_matmul_precision('high')

    cfg = DFineConfig(str(DFINE_CONFIG), resume=str(DFINE_WEIGHTS))
    cfg.yaml_cfg['eval_spatial_size'] = [INFER_SIZE, INFER_SIZE]

    checkpoint = torch.load(str(DFINE_WEIGHTS), map_location='cpu', weights_only=False)

    # Load EMA weights
    if 'ema' in checkpoint and 'module' in checkpoint['ema']:
        state = checkpoint['ema']['module']
        print('[INFO] Loading D-FINE EMA weights')
    else:
        state = checkpoint.get('model', checkpoint)
        print('[WARN] EMA weights not found, using model weights')

    print(f'[INFO] D-FINE state_dict keys: {len(state)} total')
    if DEBUG:
        print(f'[DEBUG] First 5 keys: {list(state.keys())[:5]}')

    model = cfg.model.to(DEVICE)
    model.load_state_dict(state, strict=True)
    model.eval()
    print('[INFO] D-FINE loaded with strict=True')

    try:
        model = torch.compile(model, mode='reduce-overhead')
        print('[INFO] D-FINE torch.compile enabled')
    except Exception as e:
        print(f'[WARN] D-FINE torch.compile failed: {e}')

    postprocessor = cfg.postprocessor.to(DEVICE)
    postprocessor.eval()

    return model, postprocessor

def infer_dfine_single(model, postprocessor, image_path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """D-FINE single-view 960×960"""
    image = Image.open(image_path).convert('RGB')
    orig_w, orig_h = image.size

    image_resized = image.resize((INFER_SIZE, INFER_SIZE), Image.BILINEAR)
    image_np = np.array(image_resized).astype(np.float32) / 255.0
    image_tensor = torch.from_numpy(image_np).permute(2, 0, 1).unsqueeze(0).to(DEVICE)

    with torch.inference_mode(), torch.amp.autocast('cuda', dtype=torch.bfloat16):
        outputs = model(image_tensor)

    # NOTE: dim-0 guard — single image must produce (1, 2) shape; assert batch==1
    orig_target_sizes = torch.tensor([[orig_w, orig_h]], dtype=torch.int64, device=DEVICE)
    assert orig_target_sizes.dim() == 2 and orig_target_sizes.size(0) == 1, \
        f'orig_target_sizes must be (1, 2), got {tuple(orig_target_sizes.shape)}'
    results = postprocessor(outputs, orig_target_sizes)

    boxes = results[0]['boxes'].float().cpu().numpy()
    scores = results[0]['scores'].float().cpu().numpy()
    labels = results[0]['labels'].cpu().numpy()

    # Ensure x1 < x2, y1 < y2 (box_convert may produce inverted coords if w/h negative)
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    boxes[:, 0] = np.minimum(x1, x2)
    boxes[:, 2] = np.maximum(x1, x2)
    boxes[:, 1] = np.minimum(y1, y2)
    boxes[:, 3] = np.maximum(y1, y2)

    return boxes, scores, labels

# ============ ECDet-X ============

def load_ecdet_model(use_ema=True):
    """Load ECDet-X model"""
    cfg = ECDetConfig(str(ECDET_CONFIG), resume=str(ECDET_WEIGHTS))
    cfg.yaml_cfg['eval_spatial_size'] = [INFER_SIZE, INFER_SIZE]

    model = cfg.model.to(DEVICE)

    checkpoint = torch.load(str(ECDET_WEIGHTS), map_location='cpu', weights_only=False)

    if use_ema:
        if 'ema' in checkpoint and 'module' in checkpoint['ema']:
            state_dict = checkpoint['ema']['module']
            print('[INFO] Loading ECDet EMA weights')
        elif 'ema' in checkpoint:
            state_dict = checkpoint['ema']
            print('[INFO] Loading ECDet EMA weights (no module wrapper)')
        else:
            state_dict = checkpoint.get('model', checkpoint.get('state_dict', {}))
            print('[WARN] ECDet EMA not found, using model/state_dict')
    else:
        state_dict = checkpoint['model']
        print('[INFO] Loading ECDet RAW weights')

    print(f'[INFO] ECDet state_dict keys: {len(state_dict)} total')
    if DEBUG:
        print(f'[DEBUG] First 5 keys: {list(state_dict.keys())[:5]}')

    try:
        model.load_state_dict(state_dict, strict=True)
        print('[INFO] ECDet loaded with strict=True')
    except RuntimeError as e:
        print(f'[WARN] strict=True failed: {e}')
        print('[INFO] Retrying with strict=False')
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        if missing:
            print(f'[WARN] Missing keys ({len(missing)}): {missing}')
        if unexpected:
            print(f'[WARN] Unexpected keys ({len(unexpected)}): {unexpected}')

    model.eval()

    try:
        model = torch.compile(model, mode='reduce-overhead')
        print('[INFO] ECDet torch.compile enabled')
    except Exception as e:
        print(f'[WARN] ECDet torch.compile failed: {e}')

    postprocessor = cfg.postprocessor.to(DEVICE)
    postprocessor.eval()

    return model, postprocessor

def infer_ecdet_single(model, postprocessor, image_path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """ECDet-X single-view 960×960 with ImageNet normalization"""
    image = Image.open(image_path).convert('RGB')
    orig_w, orig_h = image.size

    image_resized = image.resize((INFER_SIZE, INFER_SIZE), Image.BILINEAR)

    # ImageNet normalization (from config)
    image_np = np.array(image_resized).astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)
    image_np = (image_np - mean) / std
    image_tensor = torch.from_numpy(image_np).permute(2, 0, 1).unsqueeze(0).to(DEVICE)

    with torch.inference_mode(), torch.amp.autocast('cuda', dtype=torch.bfloat16):
        outputs = model(image_tensor)

    # NOTE: dim-0 guard — single image must produce (1, 2) shape; assert batch==1
    orig_target_sizes = torch.tensor([[orig_w, orig_h]], dtype=torch.int64, device=DEVICE)
    assert orig_target_sizes.dim() == 2 and orig_target_sizes.size(0) == 1, \
        f'orig_target_sizes must be (1, 2), got {tuple(orig_target_sizes.shape)}'
    results = postprocessor(outputs, orig_target_sizes)

    boxes = results[0]['boxes'].float().cpu().numpy()
    scores = results[0]['scores'].float().cpu().numpy()
    labels = results[0]['labels'].cpu().numpy()

    # Ensure x1 < x2, y1 < y2
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    boxes[:, 0] = np.minimum(x1, x2)
    boxes[:, 2] = np.maximum(x1, x2)
    boxes[:, 1] = np.minimum(y1, y2)
    boxes[:, 3] = np.maximum(y1, y2)

    return boxes, scores, labels

# ============ Two-Stage Fusion ============

def per_class_nms(boxes: np.ndarray, scores: np.ndarray, labels: np.ndarray, iou_threshold: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-class NMS using torchvision"""
    if len(boxes) == 0:
        return boxes, scores, labels

    boxes_t = torch.from_numpy(boxes).float()
    scores_t = torch.from_numpy(scores).float()
    labels_t = torch.from_numpy(labels).long()

    keep_indices = ops.batched_nms(boxes_t, scores_t, labels_t, iou_threshold)

    return boxes[keep_indices], scores[keep_indices], labels[keep_indices]

def two_stage_fusion(dfine_boxes: np.ndarray, dfine_scores: np.ndarray, dfine_labels: np.ndarray,
                     ecdet_boxes: np.ndarray, ecdet_scores: np.ndarray, ecdet_labels: np.ndarray,
                     image_w: int, image_h: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Two-stage fusion:
    1. D-FINE per-class NMS (IoU=0.6)
    2. WBF between D-FINE (post-NMS) and ECDet (IoU=0.55, equal weights)
    """
    # Stage 1: Per-class NMS on D-FINE
    dfine_boxes, dfine_scores, dfine_labels = per_class_nms(dfine_boxes, dfine_scores, dfine_labels, DFINE_NMS_IOU)

    if DEBUG:
        print(f'[DEBUG] After NMS: D-FINE {len(dfine_boxes)} boxes, ECDet {len(ecdet_boxes)} boxes')

    # Stage 2: WBF between two models (per-class)
    all_boxes_fused = []
    all_scores_fused = []
    all_labels_fused = []

    for class_id in range(34):
        # D-FINE class subset
        dfine_mask = dfine_labels == class_id
        dfine_cls_boxes = dfine_boxes[dfine_mask]
        dfine_cls_scores = dfine_scores[dfine_mask]

        # ECDet class subset
        ecdet_mask = ecdet_labels == class_id
        ecdet_cls_boxes = ecdet_boxes[ecdet_mask]
        ecdet_cls_scores = ecdet_scores[ecdet_mask]

        # Normalize to [0, 1]
        dfine_norm = dfine_cls_boxes.copy().astype(np.float32)
        ecdet_norm = ecdet_cls_boxes.copy().astype(np.float32)
        dfine_norm[:, [0, 2]] /= image_w
        dfine_norm[:, [1, 3]] /= image_h
        ecdet_norm[:, [0, 2]] /= image_w
        ecdet_norm[:, [1, 3]] /= image_h

        # Clip to [0, 1] before WBF
        dfine_norm = np.clip(dfine_norm, 0.0, 1.0)
        ecdet_norm = np.clip(ecdet_norm, 0.0, 1.0)

        # NOTE: Filter zero-area boxes before WBF (x1=x2 or y1=y2 → zero area → WBF warning)
        # Area threshold: 1e-6 in normalized coords ≈ 0.001px² at 1000×1000
        if len(dfine_norm) > 0:
            dfine_widths = dfine_norm[:, 2] - dfine_norm[:, 0]
            dfine_heights = dfine_norm[:, 3] - dfine_norm[:, 1]
            dfine_areas = dfine_widths * dfine_heights
            dfine_valid = dfine_areas > 1e-6
            dfine_norm = dfine_norm[dfine_valid]
            dfine_cls_scores = dfine_cls_scores[dfine_valid]

        if len(ecdet_norm) > 0:
            ecdet_widths = ecdet_norm[:, 2] - ecdet_norm[:, 0]
            ecdet_heights = ecdet_norm[:, 3] - ecdet_norm[:, 1]
            ecdet_areas = ecdet_widths * ecdet_heights
            ecdet_valid = ecdet_areas > 1e-6
            ecdet_norm = ecdet_norm[ecdet_valid]
            ecdet_cls_scores = ecdet_cls_scores[ecdet_valid]

        # Prepare WBF inputs
        boxes_list = []
        scores_list = []
        if len(dfine_norm) > 0:
            boxes_list.append(dfine_norm.tolist())
            scores_list.append(dfine_cls_scores.tolist())
        if len(ecdet_norm) > 0:
            boxes_list.append(ecdet_norm.tolist())
            scores_list.append(ecdet_cls_scores.tolist())

        if len(boxes_list) == 0:
            continue

        # WBF
        fused_boxes, fused_scores, _ = weighted_boxes_fusion(
            boxes_list,
            scores_list,
            labels_list=[np.zeros(len(b), dtype=int).tolist() for b in boxes_list],
            weights=[1.0] * len(boxes_list),
            iou_thr=WBF_IOU_THR,
            skip_box_thr=WBF_SKIP_BOX_THR
        )

        if len(fused_boxes) > 0:
            # Denormalize
            fused_boxes = np.array(fused_boxes, dtype=np.float32)
            fused_boxes[:, [0, 2]] *= image_w
            fused_boxes[:, [1, 3]] *= image_h

            all_boxes_fused.append(fused_boxes)
            all_scores_fused.append(np.array(fused_scores, dtype=np.float32))
            all_labels_fused.append(np.full(len(fused_boxes), class_id, dtype=np.int64))

    if len(all_boxes_fused) == 0:
        return np.empty((0, 4), dtype=np.float32), np.empty(0, dtype=np.float32), np.empty(0, dtype=np.int64)

    final_boxes = np.vstack(all_boxes_fused)
    final_scores = np.concatenate(all_scores_fused)
    final_labels = np.concatenate(all_labels_fused)

    return final_boxes, final_scores, final_labels

# ============ Evaluation ============

def evaluate_ensemble(dfine_model, dfine_postprocessor, ecdet_model, ecdet_postprocessor, quick: int = 0):
    """Minimal config: two single-view models + two-stage fusion"""
    print('[INFO] Running two-model ensemble (minimal config)')
    print('  D-FINE: Single-view 960×960')
    print('  ECDet-X: Single-view 960×960')
    print(f'  Stage 1: D-FINE per-class NMS (IoU={DFINE_NMS_IOU})')
    print(f'  Stage 2: WBF (IoU={WBF_IOU_THR}, weights={WBF_WEIGHTS})')

    coco_gt = COCO(str(VAL_JSON))
    image_ids = sorted(coco_gt.getImgIds())

    if quick > 0:
        image_ids = image_ids[:quick]
        print(f'[INFO] Quick mode: {len(image_ids)} images')
    else:
        print(f'[INFO] Full validation: {len(image_ids)} images')

    results = []
    start_time = time.time()

    for idx, img_id in enumerate(image_ids, 1):
        img_info = coco_gt.loadImgs(img_id)[0]
        image_path = VAL_DIR / img_info['file_name']

        if not image_path.exists():
            print(f'[WARN] Missing: {image_path}')
            continue

        # D-FINE inference
        dfine_boxes, dfine_scores, dfine_labels = infer_dfine_single(dfine_model, dfine_postprocessor, image_path)

        # ECDet inference
        ecdet_boxes, ecdet_scores, ecdet_labels = infer_ecdet_single(ecdet_model, ecdet_postprocessor, image_path)

        # Two-stage fusion
        final_boxes, final_scores, final_labels = two_stage_fusion(
            dfine_boxes, dfine_scores, dfine_labels,
            ecdet_boxes, ecdet_scores, ecdet_labels,
            img_info['width'], img_info['height']
        )

        # Convert to COCO format
        for box, score, label in zip(final_boxes, final_scores, final_labels):
            x1, y1, x2, y2 = box
            results.append({
                'image_id': img_id,
                'category_id': int(label),
                'bbox': [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                'score': float(score)
            })

        if idx % 100 == 0 or idx == len(image_ids):
            elapsed = time.time() - start_time
            print(f'[{idx}/{len(image_ids)}] {elapsed:.1f}s ({elapsed/idx:.2f}s/img)')

    elapsed = time.time() - start_time

    # COCO eval
    if len(results) == 0:
        print('[ERROR] No predictions')
        return

    # Save predictions
    out_json = Path(__file__).parent.parent / 'outputs' / 'ensemble_predictions.json'
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, 'w') as f:
        json.dump(results, f)
    print(f'[INFO] Saved predictions: {out_json}')

    coco_dt = coco_gt.loadRes(results)
    coco_eval = COCOeval(coco_gt, coco_dt, 'bbox')
    coco_eval.params.imgIds = image_ids
    coco_eval.params.iouThrs = np.array([0.5])
    coco_eval.params.maxDets = [100]

    coco_eval.evaluate()
    coco_eval.accumulate()

    # Per-class AP
    precision = coco_eval.eval['precision'][0, :, :, 0, 0]  # [R=101, K=34]
    per_class_ap = np.mean(precision, axis=0)

    print(f'\n[PER-CLASS AP@0.5]')
    cats = sorted(coco_gt.cats.items(), key=lambda x: x[0])
    for (cat_id, cat_info), ap in zip(cats, per_class_ap):
        print(f'  {cat_id:2d} {cat_info["name"]:20s} {ap:.4f}')

    coco_eval.summarize()

    ap50 = coco_eval.stats[0]

    print(f'\n[RESULT]')
    print(f'  Config: D-FINE(single) + ECDet-X(single) → 2-stage fusion')
    print(f'  mAP@0.5: {ap50:.4f}')
    print(f'  D-FINE baseline: 0.7232')
    print(f'  Target: >= 0.7232 + 0.005 = 0.7282')
    print(f'  Elapsed: {elapsed:.1f}s ({elapsed/len(image_ids):.2f}s/image)')
    print(f'  Predictions: {len(results)}')

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--quick', type=int, default=0, help='Quick mode: N images')
    args = parser.parse_args()

    print('[INFO] Loading D-FINE model...')
    dfine_model, dfine_postprocessor = load_dfine_model()

    print('[INFO] Loading ECDet-X model...')
    ecdet_model, ecdet_postprocessor = load_ecdet_model()

    evaluate_ensemble(dfine_model, dfine_postprocessor, ecdet_model, ecdet_postprocessor, args.quick)
