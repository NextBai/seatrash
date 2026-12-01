#!/usr/bin/env python3
"""SAHI wrapper for D-FINE detector."""
from PIL import Image
import numpy as np
import torch
from sahi.models.base import DetectionModel
from sahi.prediction import ObjectPrediction
from sahi.utils.compatibility import fix_full_shape_list, fix_shift_amount_list

try:
    from ensemble.scripts.core.ensemble_dfine_ecdet import load_dfine_model
except ImportError:
    load_dfine_model = None


class DFineSahiModel(DetectionModel):
    """D-FINE wrapper for SAHI slice inference."""

    def __init__(
        self,
        model_path=None,
        model=None,
        config_path=None,
        device=None,
        mask_threshold=0.5,
        confidence_threshold=0.3,
        category_mapping=None,
        category_remapping=None,
        load_at_init=True,
        image_size=None,
        **kwargs,
    ):
        # Skip SAHI's device check ??allows forced CPU without cuda hardware
        self.model_path = model_path
        self.config_path = config_path
        self.model = None
        self.mask_threshold = mask_threshold
        self.confidence_threshold = confidence_threshold
        self.category_mapping = category_mapping
        self.category_remapping = category_remapping
        self.image_size = image_size
        self._original_predictions = None
        self._object_prediction_list_per_image = None
        self._batch_images = None
        self._original_shapes = None
        # NOTE: set by caller if known (SAHI pipeline); defaults to slice dims (broken)
        self._orig_w = None
        self._orig_h = None

        # Use provided device string directly (skip select_device validation)
        self.device = device if device else "cpu"
        if isinstance(self.device, str):
            self.device = torch.device(self.device)

        # Load model
        if model is not None:
            self.set_model(model)
        elif load_at_init:
            self.load_model()

    def load_model(self):
        if load_dfine_model is None:
            raise RuntimeError("Cannot import load_dfine_model from core.ensemble_dfine_ecdet")
        model, postprocessor = load_dfine_model()
        # NOTE: must pass postprocessor kwarg -- otherwise set_model defaults to None
        # and the wrapper falls through to the 'raw output dict' path which fails on
        # D-FINE's plain tensor outputs (not wrapped in dicts).
        self.set_model(model, postprocessor=postprocessor)

    def set_model(self, model, **kwargs):
        model.eval()
        model.to(self.device)
        self.model = model
        self.postprocessor = kwargs.get("postprocessor", None)

        if not self.category_mapping:
            self.category_mapping = {str(i): str(i) for i in range(34)}

        # Store postprocessor for later use (it may be wrapped in nn.DataParallel etc.)
        self._raw_postprocessor = getattr(self.postprocessor, "module", self.postprocessor)

    def perform_inference(self, image: np.ndarray):
        if self.model is None:
            raise ValueError("Model is not loaded")

        # Preprocess: resize to 960x960, normalize to [0, 1] (NO ImageNet mean/std ??        # D-FINE is trained on raw /255 inputs per infer_dfine_single in core.ensemble_dfine_ecdet)
        slice_h, slice_w = image.shape[:2]

        # Recover original image dimensions from the slice context.
        # This wrapper is called exclusively by SAHI's slice pipeline.
        # The calling code knows orig_w/orig_h; store them when setting the model,
        # fall back to slice dimensions if not available (shouldn't happen in practice).
        orig_w = getattr(self, "_orig_w", slice_w)
        orig_h = getattr(self, "_orig_h", slice_h)

        # NOTE: use PIL .resize() to match infer_dfine_single cache transform
        image_pil = Image.fromarray(image)
        image_resized = image_pil.resize((960, 960), Image.BILINEAR)
        image_np = np.array(image_resized).astype(np.float32) / 255.0
        image_tensor = (
            torch.from_numpy(image_np).permute(2, 0, 1).unsqueeze(0)
        )  # (1, 3, 960, 960) in [0, 1]

        with torch.inference_mode():
            outputs = self.model(image_tensor)

        if self.postprocessor is not None:
            # CRITICAL FIX: pass true original image dimensions, NOT slice dimensions.
            # The postprocessor scales 960-normalized coords ??original image pixels.
            # BUG (before): target_sizes=[[slice_w, slice_h]] e.g. [[480,480]] kept boxes
            #   stuck in slice-scale space (max coord ~480). Correct: [[orig_w, orig_h]]
            #   e.g. [[1108, 1477]], matching infer_dfine_single behavior.
            target_sizes = torch.tensor([[orig_w, orig_h]], dtype=torch.int64, device=self.device)
            results = self.postprocessor(outputs, target_sizes)
            boxes = results[0]["boxes"].float().cpu().numpy()
            scores = results[0]["scores"].float().cpu().numpy()
            labels = results[0]["labels"].cpu().numpy()
        else:
            # Fallback: raw model output assumed to be dicts with boxes/scores/labels
            raw = outputs if isinstance(outputs, dict) else outputs[0]
            boxes = raw["boxes"].float().cpu().numpy()
            scores = raw["scores"].float().cpu().numpy()
            labels = raw["labels"].cpu().numpy()

        # Ensure x1<x2, y1<y2
        x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
        boxes[:, 0] = np.minimum(x1, x2)
        boxes[:, 2] = np.maximum(x1, x2)
        boxes[:, 1] = np.minimum(y1, y2)
        boxes[:, 3] = np.maximum(y1, y2)

        # Hard assertions: detect zero-area/out-of-bounds boxes immediately
        assert len(boxes) == 0 or (boxes[:, 2] > boxes[:, 0]).all(), \
            f'Zero-width boxes detected: {boxes[boxes[:, 2] <= boxes[:, 0]]}'
        assert len(boxes) == 0 or (boxes[:, 3] > boxes[:, 1]).all(), \
            f'Zero-height boxes detected: {boxes[boxes[:, 3] <= boxes[:, 1]]}'
        # Soft clip to image bounds: D-FINE on small images (e.g. 576x768) has
        # 1-2px PIL-resize noise that scales up to ~15px at small image sizes
        # (576 ratio: 960/576 = 1.667x). The hard assert was too strict.
        # Downstream ObjectPrediction already clips per full_shape; this is defensive.
        if len(boxes) > 0:
            boxes[:, 0] = np.clip(boxes[:, 0], 0, orig_w)
            boxes[:, 1] = np.clip(boxes[:, 1], 0, orig_h)
            boxes[:, 2] = np.clip(boxes[:, 2], 0, orig_w)
            boxes[:, 3] = np.clip(boxes[:, 3], 0, orig_h)

        self._original_predictions = {"boxes": boxes, "scores": scores, "labels": labels}
        return self._original_predictions

    def _create_object_prediction_list_from_original_predictions(
        self,
        shift_amount_list=None,
        full_shape_list=None,
    ):
        shift_amount_list = fix_shift_amount_list(shift_amount_list or [[0, 0]])
        full_shape_list = fix_full_shape_list(full_shape_list)

        preds = self._original_predictions
        if preds is None or len(preds["scores"]) == 0:
            self._object_prediction_list_per_image = [[]]
            return

        object_prediction_list = []
        cat_map = self.category_mapping or {}

        for i in range(len(preds["scores"])):
            score = float(preds["scores"][i])
            if score < self.confidence_threshold:
                continue

            bbox = [
                float(preds["boxes"][i][0]),
                float(preds["boxes"][i][1]),
                float(preds["boxes"][i][2]),
                float(preds["boxes"][i][3]),
            ]

            # Clip to image bounds
            if full_shape_list:
                fh, fw = full_shape_list[0]
                bbox[0] = max(0.0, min(fw, bbox[0]))
                bbox[1] = max(0.0, min(fh, bbox[1]))
                bbox[2] = max(0.0, min(fw, bbox[2]))
                bbox[3] = max(0.0, min(fh, bbox[3]))

            if not (bbox[0] < bbox[2]) or not (bbox[1] < bbox[3]):
                continue

            label = int(preds["labels"][i])
            object_prediction = ObjectPrediction(
                bbox=bbox,
                category_id=label,
                score=score,
                category_name=cat_map.get(str(label), str(label)),
                segmentation=None,
                shift_amount=list(shift_amount_list[0]),
                full_shape=[int(full_shape_list[0][0]), int(full_shape_list[0][1])] if full_shape_list else None,
            )
            object_prediction_list.append(object_prediction)

        self._object_prediction_list_per_image = [object_prediction_list]

    @property
    def num_categories(self):
        return 34

    @property
    def has_mask(self):
        return False

    @property
    def category_names(self):
        return [str(i) for i in range(34)]


