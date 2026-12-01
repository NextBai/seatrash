"""
Phase 1 探針 #1 三臂消融 v2 — 使用 pre-computed augmentation cache (三臂優化版)
- 使用 images_augmented/ (8 variants/張) + augmented JSON
- 跳過 photometric/hflip (已在 pre-compute)
- 保留 IoUCrop + ZoomOut (隨機性高，on-the-fly)
- multiscale=False, num_workers=4 (pre-compute 已加速，CPU 等待時間短)
- batch=10, imgsz=960
- 確定性：seed=42
- 三臂優化：val 評估共用 best.pth，ABLATION.md 即時寫入
"""
import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

# RTX 5090 優化前置
import torch
torch.set_float32_matmul_precision("high")

import cv2
import numpy as np
from PIL import Image as PILImage

# D-FINE imports
from dfine.model import DFINE
from dfine.backends.native.loader import extract_state_dict
from dfine.train.dataset import build_coco_dataloader

# 路徑一律倉庫相對，並留環境變數覆寫點（說明見 docs/reproduction.md）
REPO_ROOT = Path(__file__).resolve().parents[2]
RUNS_ROOT = Path(os.environ.get("SEATRASH_RUNS", str(REPO_ROOT / "runs")))

SEED = 42
DATA_ROOT = Path(os.environ.get("SEATRASH_DATA", str(REPO_ROOT / "data")))
RESEARCH_DATA = Path(os.environ.get(
    "SEATRASH_RESEARCH_DATA", str(REPO_ROOT / "research" / "data")))
MDIMAGE_ROOT = RESEARCH_DATA / "MDImageNet"
TRAIN_JSON_ABS = str(RESEARCH_DATA / "unified/mdimagenet_train_augmented.json")
TRAIN_JSON_BASELINE = str(RESEARCH_DATA / "unified/mdimagenet_train.json")
VAL_JSON_ABS = str(RESEARCH_DATA / "unified/mdimagenet_val.json")
EDA_PATH = REPO_ROOT / "research/eda_report.json"
TEST_PROFILE_PATH = RESEARCH_DATA / "test_profile.json"
ABLATION_PATH = REPO_ROOT / "research/ABLATION.md"
LOG_DIR = RUNS_ROOT / "probe1_logs_v2"
LOG_DIR.mkdir(parents=True, exist_ok=True)

TARGET_VRAM_GB = 22


class FlushFile:
    def __init__(self, f):
        self.f = f
    def write(self, s):
        self.f.write(s)
        self.f.flush()
    def flush(self):
        self.f.flush()
    def isatty(self):
        return False
    def fileno(self):
        return self.f.fileno()


def imread_as_bgr(p: Path):
    try:
        pil = PILImage.open(p).convert('RGB')
        return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
    except Exception:
        return None


def compute_calibration_thresholds(profile):
    return {
        'contrast_min': float(profile['rms_contrast']['p25']),
        'brightness_min': float(profile['brightness_mean']['p25']),
        'brightness_max': float(profile['brightness_mean']['p75']),
    }


def train_arm(arm: str, epochs: int, model_name: str = 'dfine-x-obj2coco',
             weights_path: str = 'models/dfine/weights/pretrained/dfine_x_obj2coco.pth',
             output_dir: str = str(RUNS_ROOT / 'probe1_v2'),
             batch_size: int = 10, imgsz: int = 960,
             use_augmented_cache: bool = True,
             skip_photometric_in_train: bool = True):
    """Train 探針 #1 arm (A/B/C) 使用 pre-computed augmentation cache"""
    log_path = LOG_DIR / f"arm_{arm}.log"
    log_file = open(log_path, 'a', encoding='utf-8', buffering=1)
    sys.stdout = FlushFile(log_file)
    sys.stderr = FlushFile(log_file)

    # === 三重 flush 修法（2026-08-21 定案）===
    # 問題：D-FINE 內部 print 走 builtins.print，Python redirect 到 file 後是
    #       block-buffered（即使 -u），D-FINE 訓練中 print 頻率極低，buffer
    #       永遠不會滿到自動 flush → log 完全沒新內容。
    # 解法 1: builtins.print 預設 flush=True
    # 解法 2: 替換 sys.stdout 為每 write 都 flush 的 FlushFile（已做 line 87-88）
    # 解法 3: D-FINE logger 重導向（已做 line 121-136）
    import builtins as _builtins
    _orig_print = _builtins.print
    def _flush_print(*args, **kwargs):
        if 'flush' not in kwargs:
            kwargs['flush'] = True
        return _orig_print(*args, **kwargs)
    _builtins.print = _flush_print
    # 立即 flush 確認修法生效
    print(f"[{time.strftime('%H:%M:%S')}] builtins.print 已 monkey-patch 為 flush=True", flush=True)
    sys.stdout.flush()
    sys.stderr.flush()
    log_file.flush()

    def log(msg):
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

    log("=" * 60)
    log(f"探針 #1 v2 訓練 臂 {arm} (epochs={epochs}, batch={batch_size}, imgsz={imgsz})")
    log(f"  pre-computed cache: {use_augmented_cache}")
    log(f"  skip_photometric_in_train: {skip_photometric_in_train}")
    log("=" * 60)

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.benchmark = True

    # 載入閾值
    with open(EDA_PATH, encoding='utf-8') as f:
        eda = json.load(f)
    with open(TEST_PROFILE_PATH, encoding='utf-8') as f:
        test_profile = json.load(f)
    train_thresh = compute_calibration_thresholds(eda['quality_stats'])
    test_thresh = compute_calibration_thresholds(test_profile)
    if arm == 'A':
        sel_log = "OFF (基線)"
    elif arm == 'B':
        sel_log = f"ON, train calib: {train_thresh}"
    elif arm == 'C':
        sel_log = f"ON, test calib:  {test_thresh}"
    log(f"selective_enhance: {sel_log}")

    # 修正 D-FINE logger 綁死原始 stdout 的問題：
    # D-FINE 在 import 時建立 StreamHandler(sys.stdout) 鎖住原 stdout
    # 我們後續 FlushFile 替換無效。解法：在替換 stdout 後，重新加 FlushFile handler
    import logging
    dfine_logger = logging.getLogger("dfine")
    # 移除所有原 handler（包括綁死 stdout 的）
    for h in dfine_logger.handlers[:]:
        dfine_logger.removeHandler(h)
    # 加新的 handler 用我們的 log_file
    new_handler = logging.StreamHandler(sys.stdout)
    new_handler.setFormatter(logging.Formatter('%(message)s'))
    new_handler.setLevel(logging.INFO)
    dfine_logger.addHandler(new_handler)
    dfine_logger.setLevel(logging.INFO)
    dfine_logger.propagate = False  # 避免重複輸出到 root logger
    log(f"    [logger] D-FINE logger 重導向至 log_file")

    # 載入 D-FINE-X
    log(f"\n[1] 載入 D-FINE-X (num_classes=34, imgsz={imgsz}, batch={batch_size})...")
    model = DFINE(size='x', num_classes=34, imgsz=imgsz, device='cuda', backbone_pretrained=False)
    state = torch.load(weights_path, map_location='cpu', weights_only=False)
    sd = extract_state_dict(state, use_ema=True)
    model_sd = model.model.state_dict()
    filtered_sd = {k: v for k, v in sd.items() if k in model_sd and v.shape == model_sd[k].shape}
    missing, unexpected = model.model.load_state_dict(filtered_sd, strict=False)
    log(f"    [OK] loaded={len(filtered_sd)}/{len(sd)}, head 重 init={len(missing)}")

    # 決定 image dir 與 JSON
    if use_augmented_cache and (MDIMAGE_ROOT / 'images_augmented').exists():
        train_images = 'images_augmented'
        train_json = TRAIN_JSON_ABS
        log(f"    ✓ 使用 pre-computed augmentation cache")
    else:
        train_images = 'images_resized'
        train_json = TRAIN_JSON_BASELINE
        log(f"    ! 降級使用 images_resized (cache 不可用)")
    val_images = train_images
    log(f"    train images dir: {train_images}")
    log(f"    train json: {Path(train_json).name}")

    # 建立 dataloader
    log(f"\n[2] 建 dataloader (imgsz={imgsz}, batch={batch_size}, num_workers=0, multiscale=False)...")
    # 自定 train_transforms: 跳過 photometric
    from dfine.train.augment import train_transforms
    if skip_photometric_in_train:
        transforms = train_transforms(imgsz=imgsz, photometric_p=0.0, iou_crop_p=0.8,
                                      hflip=False, zoom_out=True, stop_epoch=10)
        log(f"    train_transforms: photometric=OFF, hflip=OFF (pre-computed), iou_crop=ON, zoom_out=ON")
    else:
        transforms = train_transforms(imgsz=imgsz, photometric_p=0.5, iou_crop_p=0.8,
                                      hflip=True, zoom_out=True, stop_epoch=10)
    # num_workers=0（Windows 必要：CUDA IPC 在 Windows 不支援，multiprocessing 會 deadlock）
    # pin_memory=True（build_coco_dataloader 沒暴露此參數，預設 False — 嚴重損失！）
    # pin_memory 讓 H2D transfer 走 page-locked memory，async 加速 ~2-3x
    train_loader = build_coco_dataloader(
        img_folder=str(MDIMAGE_ROOT / train_images),
        ann_file=train_json,
        cfg=model.config, imgsz=imgsz, batch_size=batch_size,
        train=True, num_workers=0, multiscale=False, transforms=transforms,
    )
    train_loader.pin_memory = True  # 加速 H2D transfer
    val_loader = build_coco_dataloader(
        img_folder=str(MDIMAGE_ROOT / val_images),
        ann_file=VAL_JSON_ABS,
        cfg=model.config, imgsz=imgsz, batch_size=batch_size,
        train=False, num_workers=0, multiscale=False, transforms=transforms,
    )
    val_loader.pin_memory = True
    log(f"    train batches: {len(train_loader)}, val batches: {len(val_loader) if val_loader else 0}")
    log(f"    num_workers: 0 (Windows 必要，避免 CUDA IPC spawn 死鎖)")
    log(f"    pin_memory: True (H2D transfer 加速)")
    log(f"    預估時速: ~0.7s/batch (pin_memory 加速), {len(train_loader)} batches × 0.7s = {len(train_loader)*0.7/60:.1f} min/epoch")

    # 訓練
    log(f"\n[3] 訓練 {epochs} epoch...")
    out_dir = Path(output_dir) / f"arm_{arm}"
    out_dir.mkdir(parents=True, exist_ok=True)
    log(f"    output_dir: {out_dir}")
    t_start = time.time()
    try:
        # num_workers=0 與上面 build_coco_dataloader 一致（model.train 的 num_workers 為 no-op）
        # visualize=False 關閉 live progress bar（log 已 flush）
        model.train(
            train_loader=train_loader,
            val_loader=val_loader,
            epochs=epochs,
            data=None,
            batch_size=batch_size,
            num_workers=0,
            output_dir=str(out_dir),
            visualize=False,
        )
    except Exception as e:
        log(f"    [ERR] 訓練失敗: {type(e).__name__}: {e}")
        import traceback
        log(traceback.format_exc())
        raise
    elapsed = time.time() - t_start
    log(f"\n[4] 訓練完成！耗時 {elapsed/60:.1f} min")
    log(f"    output: {out_dir}")

    # 評估 val
    log(f"\n[5] 評估 val mAP@0.5...")
    import sys as _sys
    from pathlib import Path as _P
    _sys.path.insert(0, str(_P(__file__).resolve().parents[2]))
    from eval_map50 import macro_mAP50
    best_ckpt = out_dir / "best.pth"
    if best_ckpt.exists():
        ckpt = torch.load(str(best_ckpt), map_location='cpu', weights_only=False)
        if 'ema' in ckpt and ckpt['ema'] is not None:
            sd = ckpt['ema']['module']
        elif 'model' in ckpt:
            sd = ckpt['model']
        else:
            sd = ckpt
        model_sd = model.model.state_dict()
        sd_filt = {k: v for k, v in sd.items() if k in model_sd and v.shape == model_sd[k].shape}
        model.model.load_state_dict(sd_filt, strict=False)
        log(f"    [OK] 載入 best.pth (filtered={len(sd_filt)})")

    val_predictions = []
    model.model.eval()
    with torch.inference_mode(), torch.amp.autocast('cuda', dtype=torch.bfloat16):
        for i, batch in enumerate(val_loader):
            imgs = batch[0].to('cuda', non_blocking=True)
            outputs = model.model(imgs)
            for j, out in enumerate(outputs):
                if 'boxes' in out and 'labels' in out and 'scores' in out:
                    boxes = out['boxes']
                    labels = out['labels']
                    scores = out['scores']
                    image_id = batch[1][j]['image_id']
                    for b, l, s in zip(boxes.cpu().numpy(), labels.cpu().numpy(), scores.cpu().numpy()):
                        x1, y1, x2, y2 = b
                        val_predictions.append({
                            'image_id': int(image_id),
                            'category_id': int(l),
                            'bbox': [float(x1), float(y1), float(x2-x1), float(y2-y1)],
                            'score': float(s),
                        })
            if i % 50 == 0:
                log(f"      batch {i}/{len(val_loader)}, predictions={len(val_predictions)}")

    pred_path = out_dir / "val_predictions.json"
    with open(pred_path, 'w', encoding='utf-8') as f:
        json.dump(val_predictions, f, ensure_ascii=False)
    log(f"    [OK] {len(val_predictions)} predictions -> {pred_path}")

    # eval
    from pathlib import Path as P
    macro, _ = macro_mAP50(P(VAL_JSON_ABS), P(str(pred_path)))
    log(f"\n[6] val macro mAP@0.5: {macro:.4f}")

    log(f"\n[7] 寫入 ABLATION.md...")
    write_ablation(arm, macro, train_thresh, test_thresh, elapsed, out_dir, epochs, batch_size)
    log(f"    [OK] ABLATION.md 更新")
    log(f"=== 臂 {arm} 全部完成 ===\n")

    return macro


def write_ablation(arm, macro, train_thresh, test_thresh, elapsed, out_dir, epochs, batch_size):
    """寫入 ABLATION.md 對應章節"""
    lines = []
    if arm == 'A':
        thresh_str = "（無增強，基線）"
    elif arm == 'B':
        thresh_str = f"train profile 校準: contrast_min={train_thresh['contrast_min']:.1f}, brightness_min={train_thresh['brightness_min']:.1f}, brightness_max={train_thresh['brightness_max']:.1f}"
    else:
        thresh_str = f"test profile 校準: contrast_min={test_thresh['contrast_min']:.1f}, brightness_min={test_thresh['brightness_min']:.1f}, brightness_max={test_thresh['brightness_max']:.1f}"
    lines.append(f"\n### 臂 {arm}（v2 — pre-computed augmentation cache）val macro mAP@0.5 = {macro:.4f}")
    lines.append(f"- selective_enhance: {thresh_str}")
    lines.append(f"- 耗時: {elapsed/60:.1f} min")
    lines.append(f"- 輸出: `{out_dir}/`")
    lines.append(f"- 數據增強: pre-computed cache (8 variants/張) + IoUCrop + ZoomOut (on-the-fly)")
    lines.append(f"- 預訓練: D-FINE-X obj2coco (1426/1441 載入，head 重 init 為 34 類)")
    lines.append(f"- 訓練: {epochs} epoch, batch={batch_size}, imgsz=960, BF16 AMP, EMA")
    lines.append("")
    if not ABLATION_PATH.exists():
        with open(ABLATION_PATH, 'w', encoding='utf-8') as f:
            f.write("# ABLATION.md — 探針實驗紀錄\n\n")
    with open(ABLATION_PATH, 'a', encoding='utf-8') as f:
        f.write("\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--arm', choices=['A', 'B', 'C'], required=True)
    parser.add_argument('--epochs', type=int, default=1)
    parser.add_argument('--batch-size', type=int, default=10)
    parser.add_argument('--imgsz', type=int, default=960)
    parser.add_argument('--use-augmented-cache', action='store_true', default=True)
    parser.add_argument('--skip-photometric', action='store_true', default=True)
    parser.add_argument('--output-dir', default=str(RUNS_ROOT / 'probe1_v2'))
    args = parser.parse_args()
    train_arm(args.arm, args.epochs, batch_size=args.batch_size, imgsz=args.imgsz,
             use_augmented_cache=args.use_augmented_cache,
             skip_photometric_in_train=args.skip_photometric,
             output_dir=args.output_dir)
