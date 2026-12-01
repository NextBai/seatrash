"""Z3 v3: RF-DETR-L 修正版重訓 (VRAM 達 7 成 + AUG_AGGRESSIVE)
- batch=16 grad_accum=1 (effective 16, VRAM 預期 25 GB / 78%)
- aug_config = AUG_AGGRESSIVE 移除 VerticalFlip (海洋垃圾物體上下不對稱)
- num_workers=8, pin_memory, prefetch_factor=4, persistent_workers
- 其他 Z3 修正保持: multi_scale=False, expanded_scales=False, warmup=1.0, ema=0.999
"""
import sys
import io as _pwu
if sys.stdout.encoding and sys.stdout.encoding.lower() not in ('utf-8', 'utf8'):
    try:
        sys.stdout = _pwu.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    except Exception:
        pass
if sys.stderr.encoding and sys.stderr.encoding.lower() not in ('utf-8', 'utf8'):
    try:
        sys.stderr = _pwu.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')
    except Exception:
        pass
del _pwu

from pathlib import Path
import json
import os
import subprocess

# 路徑一律倉庫相對，並留環境變數覆寫點（說明見 docs/reproduction.md）
REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = Path(os.environ.get("SEATRASH_DATA", str(REPO_ROOT / "data")))
RESEARCH_DATA = Path(os.environ.get(
    "SEATRASH_RESEARCH_DATA", str(REPO_ROOT / "research" / "data")))
MODELS_ROOT = REPO_ROOT / "models"
sys.path.insert(0, str(REPO_ROOT))


def ensure_coco_data() -> None:
    coco_dir = RESEARCH_DATA / "splits_coco"
    if coco_dir.exists():
        return
    src_images = DATA_ROOT / "splits" / "images"
    src_annotations = DATA_ROOT / "splits"
    ps_script = f'''
$cocoDir = "{coco_dir}"
$srcImages = "{src_images}"
$srcAnnotations = "{src_annotations}"
if (Test-Path $cocoDir) {{ Remove-Item $cocoDir -Recurse -Force }}
New-Item -ItemType Directory $cocoDir | Out-Null
New-Item -ItemType Junction -Path (Join-Path $cocoDir "train2017") -Target (Join-Path $srcImages "train") | Out-Null
New-Item -ItemType Junction -Path (Join-Path $cocoDir "val2017") -Target (Join-Path $srcImages "val") | Out-Null
New-Item -ItemType Directory (Join-Path $cocoDir "annotations") | Out-Null
New-Item -ItemType HardLink -Path (Join-Path $cocoDir "annotations\\instances_train2017.json") -Target (Join-Path $srcAnnotations "train_dcp.json") | Out-Null
New-Item -ItemType HardLink -Path (Join-Path $cocoDir "annotations\\instances_val2017.json") -Target (Join-Path $srcAnnotations "val.json") | Out-Null
Write-Output "OK"
'''
    result = subprocess.run(
        ["powershell.exe", "-ExecutionPolicy", "Bypass", "-Command", ps_script],
        capture_output=True, text=True
    )
    if "OK" not in result.stdout:
        raise RuntimeError(f"Data setup failed: {result.stderr}")


def main() -> None:
    import warnings
    warnings.filterwarnings("ignore", message=r".*patch size 16.*")
    warnings.filterwarnings("ignore", message=r".*positional encoding.*")

    ensure_coco_data()

    from rfdetr import RFDETRLarge
    from rfdetr.datasets.aug_configs import AUG_AGGRESSIVE

    checkpoint_dir = MODELS_ROOT / "rfdetr" / "weights"  # 訓練產物不進版控（見 .gitignore）
    OUTPUT_DIR = str(checkpoint_dir)

    print("=" * 80)
    print("Z3 v3: RF-DETR-L 修正版重訓 (VRAM 達 7 成 + AUG_AGGRESSIVE)")
    print("=" * 80)
    print("  vs Z3 (v1) 變更:")
    print("    batch_size: 6 -> 16 (VRAM 預期 25-27 GB / 78-85%)")
    print("    grad_accum_steps: 4 -> 1 (effective 16)")
    print("    num_workers: 4 -> 8, pin_memory=True, prefetch_factor=4, persistent_workers=True")
    print("    aug_config: flat-dict (broken) -> AUG_AGGRESSIVE 預設 (Context7 官方)")
    print("    VerticalFlip 移除 (海洋垃圾物體上下不對稱, 0.5 概率會傷害模型)")
    print("  vs Z3 v2 變更:")
    print("    batch_size: 12 -> 16")
    print("    aug_config 從 broken 改為 AUG_AGGRESSIVE")
    print()

    # Z3 v3 aug_config: Context7 官方 AUG_AGGRESSIVE 但移除 VerticalFlip
    aug_config = {k: v for k, v in AUG_AGGRESSIVE.items() if k != 'VerticalFlip'}
    print(f"  AUG_AGGRESSIVE 內容: {list(AUG_AGGRESSIVE.keys())}")
    print(f"  移除 VerticalFlip 後: {list(aug_config.keys())}")
    print()

    model = RFDETRLarge(num_classes=34, resolution=960)

    train_config = dict(
        epochs=60,
        lr=1e-4,
        lr_encoder=1.5e-4,
        # === VRAM 最佳化 (vs Z3 v1: 6 -> 16) ===
        batch_size=16,
        grad_accum_steps=1,
        # === dataloader 最佳化 ===
        num_workers=8,
        pin_memory=True,
        prefetch_factor=4,
        persistent_workers=True,
        # === 保持不變 ===
        ema_decay=0.999,
        ema_tau=100,
        warmup_epochs=1.0,
        early_stopping=False,
        multi_scale=False,
        expanded_scales=False,
        checkpoint_interval=1,
        weight_decay=1e-4,
        clip_max_norm=0.1,
        progress_bar="tqdm",
        tensorboard=True,
        amp_dtype="auto",
        optimizer="adamw",
        scale_jitter=False,
        augmentation_backend="cpu",
        seed=None,
        dataset_file="coco",
        dataset_dir=str(RESEARCH_DATA / "splits_coco"),
        output_dir=OUTPUT_DIR,
        accelerator="gpu",
        devices=1,
    )

    print("\n=== Resolved train_config (Z3 v3) ===")
    for k, v in sorted(train_config.items()):
        print(f"  {k}: {v}")
    print("\n=== Resolved aug_config ===")
    for k, v in sorted(aug_config.items()):
        print(f"  {k}: {v}")

    cfg_path = Path(OUTPUT_DIR) / "z3_v3_resolved_config.json"
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cfg_path, 'w') as f:
        json.dump({'train_config': train_config, 'aug_config': aug_config,
                   'notes': 'Z3 v3 with VRAM optimization (batch 16) + AUG_AGGRESSIVE (VerticalFlip removed)'},
                  f, indent=2)
    print(f"\n  Saved resolved config: {cfg_path}")
    print(f"  Dataset: data/splits_coco (junction + hardlink)")
    print(f"  Device : cuda (1 GPU)")
    print(f"  VRAM 預期: 25-27 GB / 32 GB (78-85%)")
    print(f"  Epoch 預估: 14-16 min (vs Z3 v1 11 min, batch 16 + augmentations 開銷)")
    print(f"  60 epochs 預估: 14-16 hr")
    print("-" * 80)

    model.train(
        **train_config,
        aug_config=aug_config,
        notes="Z3 v3 SeaTrash RF-DETR-L 960px VRAM-AUG-optimized",
        lr_scheduler="cosine",
        lr_scheduler_kwargs=dict(min_factor=0.01),
    )

    print("\n[Z3 v3] Training complete (60 epochs, no early stopping)")


if __name__ == '__main__':
    main()
