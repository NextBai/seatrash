#!/usr/bin/env python3
"""Smoke: one letterbox batch. Must be 960x960 with bottom-right pad, boxes in [0,1]."""
import os
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "external" / "D-FINE"))
os.chdir(PROJECT / "external" / "D-FINE")

from src.core import YAMLConfig

def main():
    cfg_path = PROJECT / "external" / "D-FINE" / "configs" / "dfine" / "custom" / "objects365" / "dfine_hgnetv2_x_mdimg_letterbox.yml"
    cfg = YAMLConfig(str(cfg_path))
    cfg.yaml_cfg["train_dataloader"]["num_workers"] = 0
    cfg.yaml_cfg["train_dataloader"]["prefetch_factor"] = None
    loader = cfg.train_dataloader
    batch = next(iter(loader))
    images, targets = batch
    print("images", tuple(images.shape), images.dtype, float(images.min()), float(images.max()))
    assert images.shape[-2:] == (960, 960), images.shape
    t0 = targets[0]
    print("target keys", list(t0.keys()))
    boxes = t0["boxes"]
    print("boxes", boxes.shape, boxes[:3] if len(boxes) else boxes)
    if len(boxes):
        assert float(boxes.min()) >= -1e-3, boxes.min()
        assert float(boxes.max()) <= 1.0 + 1e-3, boxes.max()
    print("SMOKE_OK")


if __name__ == "__main__":
    main()
