#!/usr/bin/env python3
"""SAHI wrapper for ECDet-X detector."""
from PIL import Image
import numpy as np
import torch
from sahi.models.base import DetectionModel
from sahi.prediction import ObjectPrediction
from sahi.utils.compatibility import fix_full_shape_list, fix_shift_amount_list

try:
    from ensemble.scripts.core.ensemble_dfine_ecdet import load_ecdet_model
except ImportError:
    load_ecdet_model = None


class ECDetSahiModel(DetectionModel):
    """ECDet-X wrapper for SAHI slice inference."""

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
        # NOTE: set by caller (SAHI pipeline); defaults to slice dims (broken)
        self._orig_w = None
        self._orig_h = None

        self.device = device if device else "cpu"
        if isinstance(self.device, str):
            self.device = torch.device(self.device)

        if model is not None:
            self.set_model(model)
        elif load_at_init:
            self.load_model()

    def load_model(self):
        if load_ecdet_model is None:
            raise RuntimeError("Cannot import load_ecdet_model from core.ensemble_dfine_ecdet")
        model, postprocessor = load_ecdet_model()
        self.set_model(model)

    def set_model(self, model, **kwargs):
        model.eval()
        model.to(self.device)
        self.model = model
        self.postprocessor = kwargs.get("postprocessor", None)

        if not self.category_mapping:
            self.category_mapping = {str(i): str(i) for i in range(34)}

    def perform_inference(self, image: np.ndarray):
        if self.model is None:
            raise ValueError("Model is not loaded")

        # Preprocess: resize to 960x960, ImageNet normalize, tensor CHW
        slice_h, slice_w = image.shape[:2]

        # Use stored original image dimensions if available; otherwise fall back to slice dims
        # (fallback is broken ??boxes stay stuck in slice-space)
        orig_w = self._orig_w if self._orig_w is not None else slice_w
        orig_h = self._orig_h if self._orig_h is not None else slice_h

        # Preprocess: match infer_ecdet_single — PIL resize then numpy ImageNet normalize
        image_pil = Image.fromarray(image)
        image_resized = image_pil.resize((960, 960), Image.BILINEAR)
        image_np = np.array(image_resized).astype(np.float32) / 255.0

        # ImageNet normalization (numpy, CPU — matches infer_ecdet_single)
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)
        image_np = (image_np - mean) / std
        image_tensor = torch.from_numpy(image_np).permute(2, 0, 1).unsqueeze(0)  # (1, 3, 960, 960)

        with torch.inference_mode():
            outputs = self.model(image_tensor)

        if self.postprocessor is not None:
            # CRITICAL FIX: pass true original image dimensions, NOT slice dimensions.
            # BUG (before): target_sizes=[[slice_w, slice_h]] e.g. [[480,480]] kept boxes
            #   stuck in slice-space (max coord ~480). Correct: [[orig_w, orig_h]]
            #   e.g. [[1108, 1477]], matching infer_dfine_single behavior.
            target_sizes = torch.tensor([[orig_w, orig_h]], dtype=torch.int64, device=self.device)
            results = self.postprocessor(outputs, target_sizes)
            boxes = results[0]["boxes"].float().cpu().numpy()
            scores = results[0]["scores"].float().cpu().numpy()
            labels = results[0]["labels"].cpu().numpy()
        else:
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
        if len(boxes) > 0:
            assert (boxes[:, 0] >= -100).all() and (boxes[:, 2] <= orig_w + 100).all(), \
                f'Boxes outside width [{0},{orig_w}]: min={boxes[:,0].min():.1f} max={boxes[:,2].max():.1f}'
            assert (boxes[:, 1] >= -100).all() and (boxes[:, 3] <= orig_h + 100).all(), \
                f'Boxes outside height [{0},{orig_h}]: min={boxes[:,1].min():.1f} max={boxes[:,3].max():.1f}'

        self._original_predictions = {"boxes": boxes, "scores": scores, "labels": labels}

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

