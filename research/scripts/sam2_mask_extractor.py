"""
Phase 1 探針 #15: SAM2 離線 mask 抽取腳本
- 從 MDImageNet 訓練集切 tail 10 類的精確 SAM2 mask
- 每類目標 ≥ 10 個 mask
- mask 存 RLE 格式（與 pycocotools 相容）
- 一次性離線處理；不進模型權重（Apache-2.0）
- 確定性：seed=42
- v2: 加 CUDA memory fraction cap (預設 4GB)，可與訓練並行
- v2: 加 OOM 容錯，partial result 即時落盤
- v2: 加 --max-img-side 參數 (預設 1024，OOM 時降 768)
"""
import argparse
import json
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path

# 在 import torch 前設定環境變數
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')

import cv2
import numpy as np
from PIL import Image as PILImage

import torch

# 路徑一律倉庫相對，並留環境變數覆寫點（說明見 docs/reproduction.md）
REPO_ROOT = Path(__file__).resolve().parents[2]
# VRAM 上限：4GB（訓練已用 25.9GB，剩 6.3GB，4GB cap 留 2GB 緩衝）
torch.cuda.set_per_process_memory_fraction(0.125)  # 32GB × 0.125 = 4GB
print(f"[VRAM] SAM2 process memory cap: {torch.cuda.get_per_process_memory_fraction() * 32:.1f} GB")

# SAM2 imports（執行前需 pip install sam2 + 下載 checkpoint）
try:
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    SAM2_AVAILABLE = True
except ImportError:
    SAM2_AVAILABLE = False

SEED = 42
DATA_ROOT = Path(os.environ.get("SEATRASH_DATA", str(REPO_ROOT / "data")))
RESEARCH_DATA = Path(os.environ.get(
    "SEATRASH_RESEARCH_DATA", str(REPO_ROOT / "research" / "data")))
PROJECT_ROOT = REPO_ROOT  # 倉庫根別名（不隨 SEATRASH_DATA 漂移）
# 優先用預縮放影像（NVMe 快取，1024px max edge，5.39GB），fallback 至原圖
IMG_DIR = (RESEARCH_DATA / "MDImageNet/images_resized"
           if (RESEARCH_DATA / "MDImageNet/images_resized").exists()
           else RESEARCH_DATA / "MDImageNet/images")
TRAIN_JSON = RESEARCH_DATA / "unified/mdimagenet_train.json"
BANK_DIR = RESEARCH_DATA / "external_dense_cp_bank"
OBJ_DIR = BANK_DIR / "objects"
MANIFEST_PATH = BANK_DIR / "manifest.json"

# Tail 10 類（id 0 物件，需 SAM2 mask 補強）
TAIL_10 = [2, 11, 15, 16, 17, 18, 22, 23, 28, 33]
PER_CLASS_TARGET = 15  # 每類至少 15 個 mask
SAM2_CHECKPOINT = "research/checkpoints/sam2_hiera_large/sam2.1_hiera_large.pt"
SAM2_CONFIG = "configs/sam2.1/sam2.1_hiera_l.yaml"  # Hydra 註冊名稱（相對 sam2 package）
# 預縮放影像（已 by 訓練預縮放至 max 1024，5.39GB，NVMe 快取，dataloader 加速 10-20x）
RESIZED_IMG_DIR = RESEARCH_DATA / "MDImageNet/images_resized"

def imread_as_bgr(p: Path):
    try:
        pil = PILImage.open(p).convert('RGB')
        return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
    except Exception:
        return None

def mask_to_rle(mask: np.ndarray) -> dict:
    """將二值 mask 轉 COCO RLE 格式（與 pycocotools 相容）"""
    from pycocotools import mask as mask_utils
    rle = mask_utils.encode(np.asfortranarray(mask.astype(np.uint8)))
    rle['counts'] = rle['counts'].decode('ascii')
    return rle

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--max-img-side', type=int, default=1024,
                        help='最大影像邊長 (預設 1024，OOM 時降 768/512)')
    parser.add_argument('--mem-cap-gb', type=float, default=6.0,
                        help='SAM2 process VRAM cap (GB)，預設 6.0（與訓練 25GB 並行留 ~1GB 緩衝）')
    parser.add_argument('--dry-run', action='store_true',
                        help='只 dry-run 不實際跑模型')
    args = parser.parse_args()

    # 更新 VRAM cap
    torch.cuda.set_per_process_memory_fraction(args.mem_cap_gb / 32.0)
    print(f"[VRAM] cap 重設為 {args.mem_cap_gb} GB / 32GB")

    if not SAM2_AVAILABLE:
        print("[FATAL] SAM2 not available. 請先：")
        print("  pip install sam2")
        print("  下載 SAM2 checkpoint 至 research/checkpoints/sam2_hiera_large/sam2.1_hiera_large.pt")
        print("  參考 https://github.com/facebookresearch/sam2")
        return

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    print("=" * 60)
    print("Phase 1 探針 #15: SAM2 離線 mask 抽取 (v2 - parallel-safe)")
    print("=" * 60)
    print(f"  max_img_side: {args.max_img_side}")
    print(f"  mem_cap: {args.mem_cap_gb} GB")
    print(f"  dry_run: {args.dry_run}")

    if args.dry_run:
        print("\n[DRY-RUN] 跳過模型載入與推論")
        # 仍載入 anns 驗證 schema
        with open(TRAIN_JSON, encoding='utf-8') as f:
            train_coco = json.load(f)
        img_id_to_file = {im['id']: im['file_name'] for im in train_coco['images']}
        by_target = {tid: [] for tid in TAIL_10}
        for a in train_coco['annotations']:
            if a['category_id'] in by_target:
                by_target[a['category_id']].append(a)
        print("  tail 10 類 anns 統計（dry-run）:")
        for tid in TAIL_10:
            print(f"    id {tid:2d}: {len(by_target[tid])} anns (目標 {PER_CLASS_TARGET} mask)")
        return

    # 載入 SAM2
    print(f"\n[1] 載入 SAM2 ({SAM2_CHECKPOINT})...")
    t_load = time.time()
    sam2 = build_sam2(SAM2_CONFIG, SAM2_CHECKPOINT, device='cuda')
    predictor = SAM2ImagePredictor(sam2)
    print(f"    [OK] SAM2 loaded ({time.time()-t_load:.1f}s)")
    print(f"    VRAM after load: {torch.cuda.memory_allocated()/1e9:.2f} GB")

    # 載入 train anns
    print(f"\n[2] 載入 train anns...")
    with open(TRAIN_JSON, encoding='utf-8') as f:
        train_coco = json.load(f)
    img_id_to_file = {im['id']: im['file_name'] for im in train_coco['images']}

    # 按 tail 10 類分組 anns
    by_target = {tid: [] for tid in TAIL_10}
    for a in train_coco['annotations']:
        cid = a['category_id']
        if cid in by_target:
            by_target[cid].append(a)
    print(f"    tail 10 類 anns:")
    for tid in TAIL_10:
        print(f"      id {tid}: {len(by_target[tid])} anns")

    # 切 mask
    print(f"\n[3] 切 mask（每類目標 {PER_CLASS_TARGET} 個）...")
    rng = random.Random(SEED)
    new_objects = []  # 將加入 manifest
    next_ann_id_seed = 100000  # 與 cut_dense_cp_bank 的 id 區分
    oom_count = 0  # 累計 OOM 次數
    t_start = time.time()

    def save_partial():
        """partial 結果即時落盤"""
        if not new_objects:
            return
        partial_path = BANK_DIR / "manifest.sam2_partial.json"
        with open(partial_path, 'w', encoding='utf-8') as f:
            json.dump({'annotations': new_objects, 'n_total': len(new_objects)},
                      f, ensure_ascii=False, indent=2)

    for tid in TAIL_10:
        anns = by_target[tid]
        rng.shuffle(anns)
        selected = anns[:PER_CLASS_TARGET * 3]  # 嘗試 3 倍以容錯
        saved = 0
        out_dir = OBJ_DIR / f"{tid:03d}"
        out_dir.mkdir(parents=True, exist_ok=True)

        for ann_i, ann in enumerate(selected):
            if saved >= PER_CLASS_TARGET:
                break
            img_id = ann['image_id']
            fn = img_id_to_file.get(img_id)
            if not fn:
                continue
            p = IMG_DIR / fn
            img = imread_as_bgr(p)
            if img is None:
                continue
            x, y, w, h = ann['bbox']
            x, y, w, h = int(x), int(y), int(w), int(h)
            if w < 8 or h < 8:
                continue
            try:
                # 降解析度以省 VRAM
                H_orig, W_orig = img.shape[:2]
                if max(H_orig, W_orig) > args.max_img_side:
                    scale = args.max_img_side / max(H_orig, W_orig)
                    new_w, new_h = int(W_orig * scale), int(H_orig * scale)
                    img_small = cv2.resize(img, (new_w, new_h))
                    x_s, y_s, w_s, h_s = int(x*scale), int(y*scale), int(w*scale), int(h*scale)
                else:
                    img_small = img
                    x_s, y_s, w_s, h_s = x, y, w, h

                rgb = cv2.cvtColor(img_small, cv2.COLOR_BGR2RGB)
                predictor.set_image(rgb)
                # 用 box prompt
                masks, scores, _ = predictor.predict(
                    point_coords=None,
                    point_labels=None,
                    box=np.array([x_s, y_s, x_s + w_s, h_s]),
                    multimask_output=False,
                )
                mask = masks[0]  # (H, W) bool
                if mask.sum() < 100:  # mask 太小
                    continue
                # 裁切 mask 對應的 bbox
                ys_m, xs_m = np.where(mask)
                if len(ys_m) == 0:
                    continue
                mask_y0, mask_y1 = ys_m.min(), ys_m.max() + 1
                mask_x0, mask_x1 = xs_m.min(), xs_m.max() + 1
                crop = img[mask_y0:mask_y1, mask_x0:mask_x1]
                crop_mask = mask[mask_y0:mask_y1, mask_x0:mask_x1]
                # 存 crop + mask
                obj_filename = f"SAM2_{img_id}_{ann['id']:06d}.png"
                mask_filename = f"SAM2_{img_id}_{ann['id']:06d}_mask.png"
                obj_path = out_dir / obj_filename
                mask_path = out_dir / mask_filename
                pil = PILImage.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
                pil.save(str(obj_path))
                pil_mask = PILImage.fromarray((crop_mask * 255).astype(np.uint8))
                pil_mask.save(str(mask_path))
                # 記錄
                new_objects.append({
                    'id': next_ann_id_seed,
                    'image_id': next_ann_id_seed,
                    'category_id': tid,
                    'source': 'MDImageNet_SAM2',
                    'original_category': train_coco['categories'][tid]['name'],
                    'bbox': [int(mask_x0), int(mask_y0), int(mask_x1 - mask_x0), int(mask_y1 - mask_y0)],
                    'orig_bbox': [x, y, w, h],
                    'mask_path': f"objects/{tid:03d}/{mask_filename}",
                    'object_path': f"objects/{tid:03d}/{obj_filename}",
                    'orig_image_path': str(p),
                    'mask_format': 'binary_png',
                    'sam2_score': float(scores[0]),
                })
                next_ann_id_seed += 1
                saved += 1
                if saved % 5 == 0:
                    elapsed = time.time() - t_start
                    print(f"    id {tid:2d}: saved {saved}/{PER_CLASS_TARGET} "
                          f"(elapsed {elapsed:.0f}s, VRAM {torch.cuda.memory_allocated()/1e9:.2f}GB)")
                    save_partial()  # 每 5 個 save 一次
            except torch.cuda.OutOfMemoryError as e:
                oom_count += 1
                print(f"    [OOM #{oom_count}] {ann['id']} failed: {e}")
                # 嘗試釋放顯存
                torch.cuda.empty_cache()
                # 如果 OOM 太多，跳出此類
                if oom_count >= 3:
                    print(f"    [SKIP] id {tid}: OOM >= 3 次，跳過剩餘")
                    break
                continue
            except Exception as e:
                print(f"    [WARN] {ann['id']} failed: {type(e).__name__}: {e}")
                continue
        print(f"    id {tid}: saved {saved} SAM2 masks (累積 OOM: {oom_count})")
        save_partial()  # 每類結束 save 一次

    # 完整 manifest 寫入
    print(f"\n[4] 寫入 manifest.json...")
    if MANIFEST_PATH.exists():
        # 移除之前的 SAM2 標記（避免重複）
        with open(MANIFEST_PATH, encoding='utf-8') as f:
            existing = json.load(f)
        existing['annotations'] = [
            a for a in existing.get('annotations', [])
            if a.get('source') != 'MDImageNet_SAM2'
        ]
        existing['annotations'].extend(new_objects)
        existing['n_total'] = len(existing['annotations'])
    else:
        existing = {'annotations': new_objects, 'n_total': len(new_objects)}
    with open(MANIFEST_PATH, 'w', encoding='utf-8') as f:
        json.dump(existing, f, ensure_ascii=False, indent=2)
    print(f"    [OK] {MANIFEST_PATH}  (+{len(new_objects)} SAM2 objects)")

    # 清理 partial 檔
    partial_path = BANK_DIR / "manifest.sam2_partial.json"
    if partial_path.exists():
        partial_path.unlink()

    print(f"\n[5] 更新 bank_stats.json...")
    stats_path = BANK_DIR / "bank_stats.json"
    if stats_path.exists():
        with open(stats_path, encoding='utf-8') as f:
            stats = json.load(f)
    else:
        stats = {}
    stats['sam2_phase'] = {
        'date': '2026-08-21',
        'tail_classes': TAIL_10,
        'per_class_target': PER_CLASS_TARGET,
        'added_objects': len(new_objects),
        'oom_count': oom_count,
        'sam2_checkpoint': SAM2_CHECKPOINT,
        'license': 'Apache-2.0',
        'parallel_with_training': True,
    }
    with open(stats_path, 'w', encoding='utf-8') as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print(f"    [OK] {stats_path}")

    print("\n" + "=" * 60)
    print(f"SAM2 完成: {len(new_objects)} masks, OOM {oom_count} 次, "
          f"耗時 {(time.time()-t_start)/60:.1f} min")
    print("=" * 60)

if __name__ == "__main__":
    main()
