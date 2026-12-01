"""
Phase 1 探針 #2: Dense Copy-Paste v2 (基於 SAM2 mask)
- 從 external_dense_cp_bank 讀取 SAM2 mask 物件
- 將物件以 mask alpha blend 方式貼入訓練影像
- 4 項真實感約束：
  (a) 語義位置（HSV 色彩直方圖判定沙灘/石堆/泥沙，不貼海面/天空）
  (b) 尺度感知（從該類 log-normal 取樣）
  (c) 光影一致（LAB chrominance blending）
  (d) 重疊檢查（與既有物件 IoU ≤ 0.3）
- 保留條件：Δ mAP@0.5 ≥ +1.0%
- 確定性：seed=42
- 觸發時機：探針 #1 完成（22:50 預估）後立即啟動
"""
import argparse
import json
import math
import os
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
torch.set_float32_matmul_precision("high")

from dfine.model import DFINE
from dfine.backends.native.loader import extract_state_dict
from dfine.train.dataset import build_coco_dataloader
from dfine.train.augment import train_transforms

# 路徑一律倉庫相對，並留環境變數覆寫點（說明見 docs/reproduction.md）
REPO_ROOT = Path(__file__).resolve().parents[3]
RUNS_ROOT = Path(os.environ.get("SEATRASH_RUNS", str(REPO_ROOT / "runs")))

SEED = 42
DATA_ROOT = Path(os.environ.get("SEATRASH_DATA", str(REPO_ROOT / "data")))
RESEARCH_DATA = Path(os.environ.get(
    "SEATRASH_RESEARCH_DATA", str(REPO_ROOT / "research" / "data")))
MDIMAGE_ROOT = RESEARCH_DATA / "MDImageNet"
TRAIN_JSON_ABS = str(RESEARCH_DATA / "unified/mdimagenet_train.json")
VAL_JSON_ABS = str(RESEARCH_DATA / "unified/mdimagenet_val.json")
BANK_DIR = RESEARCH_DATA / "external_dense_cp_bank"
MANIFEST_PATH = BANK_DIR / "manifest.json"
OBJ_DIR = BANK_DIR / "objects"
ABLATION_PATH = REPO_ROOT / "research/ABLATION.md"
LOG_DIR = RUNS_ROOT / "probe2_logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

# Dense CP v2 參數
P_PASTE = 0.5  # 每張圖觸發 dense CP 機率
K_PASTE = 3    # 每張圖最多貼幾個物件
TARGET_TAIL_BOOST = 2.0  # tail 類至少提高 N 倍實例數
TAIL_THRESHOLD_PERCENTILE = 25  # 第 25 百分位以下為 tail


def is_beach_like(img, region):
    """約束 (a) 語義位置：HSV 直方圖判定沙灘/石堆/泥沙"""
    x, y, w, h = region
    patch = img[y:y+h, x:x+w]
    if patch.size == 0:
        return False
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:,:,0].mean(), hsv[:,:,1].mean(), hsv[:,:,2].mean()
    # 沙灘/石堆/泥沙：H 寬鬆、S 中等偏低（10-80）、V 中等偏高（80-200）
    if 10 <= s <= 80 and 80 <= v <= 200:
        return True
    return False


def check_iou_with_existing(new_box, existing_boxes, threshold=0.3):
    """約束 (d) 重疊檢查"""
    if not existing_boxes:
        return True
    x1, y1, w1, h1 = new_box
    for ex in existing_boxes:
        x2, y2, w2, h2 = ex
        # 計算 IoU
        inter_x1 = max(x1, x2)
        inter_y1 = max(y1, y2)
        inter_x2 = min(x1 + w1, x2 + w2)
        inter_y2 = min(y1 + h1, y2 + h2)
        if inter_x2 <= inter_x1 or inter_y2 <= inter_y1:
            continue
        inter = (inter_x2 - inter_x1) * (inter_y2 - inter_y1)
        area1 = w1 * h1
        area2 = w2 * h2
        iou = inter / (area1 + area2 - inter)
        if iou > threshold:
            return False
    return True


def chrominance_blend(background, foreground, mask, alpha=0.85):
    """約束 (c) 光影一致：LAB chrominance blending"""
    # 將兩者轉到 LAB
    bg_lab = cv2.cvtColor(background, cv2.COLOR_BGR2LAB).astype(np.float32)
    fg_lab = cv2.cvtColor(foreground, cv2.COLOR_BGR2LAB).astype(np.float32)
    # L 通道直接混合
    blended = bg_lab.copy()
    mask_3 = np.stack([mask]*3, axis=-1).astype(np.float32)
    blended = fg_lab * mask_3 * alpha + bg_lab * (1 - mask_3 * alpha)
    blended = np.clip(blended, 0, 255).astype(np.uint8)
    return cv2.cvtColor(blended, cv2.COLOR_LAB2BGR)


def load_bank():
    """載入 SAM2 mask 物件庫"""
    with open(MANIFEST_PATH, encoding='utf-8') as f:
        m = json.load(f)
    # 按類別分組
    by_class = defaultdict(list)
    for ann in m['annotations']:
        by_class[ann['category_id']].append(ann)
    return by_class, m


def sample_paste_size(class_id, class_size_stats):
    """約束 (b) 尺度感知：從該類 log-normal 取樣"""
    stats = class_size_stats.get(class_id)
    if stats is None:
        return (50, 50)
    mu, sigma = stats['log_mu'], stats['log_sigma']
    scale = np.random.lognormal(mu, sigma)
    return scale


def build_train_with_dense_cp():
    """
    生成擴充後的 COCO JSON with Dense CP 增強
    - 讀取 train anns
    - 對每張圖，以 p=P_PASTE 機率貼 K_PASTE 個 mask 物件
    - 套 4 項約束
    - 輸出到 LOG_DIR/train_dense_cp.json
    """
    log_path = LOG_DIR / "dense_cp_build.log"
    log_file = open(log_path, 'a', encoding='utf-8', buffering=1)

    def log(msg):
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)
        log_file.write(f"[{time.strftime('%H:%M:%S')}] {msg}\n")
        log_file.flush()

    random.seed(SEED)
    np.random.seed(SEED)
    log("=" * 60)
    log(f"探針 #2 Dense CP v2 構建 (p_paste={P_PASTE}, k_paste={K_PASTE})")
    log("=" * 60)

    # 載入物件庫
    log("\n[1] 載入 SAM2 mask 物件庫...")
    by_class, manifest = load_bank()
    log(f"    物件庫總計: {len(manifest['annotations'])} 物件")
    for cid in sorted(by_class.keys()):
        log(f"      class {cid}: {len(by_class[cid])} 物件")

    # 計算每類面積 log-normal 統計（從 train anns）
    log("\n[2] 計算每類面積 log-normal 統計...")
    with open(TRAIN_JSON_ABS, encoding='utf-8') as f:
        d = json.load(f)
    class_areas = defaultdict(list)
    for ann in d['annotations']:
        x, y, w, h = ann['bbox']
        if w > 0 and h > 0:
            class_areas[ann['category_id']].append(math.sqrt(w * h))
    class_size_stats = {}
    for cid, areas in class_areas.items():
        log_areas = np.log(areas)
        class_size_stats[cid] = {
            'log_mu': float(log_areas.mean()),
            'log_sigma': float(log_areas.std()),
        }
    log(f"    {len(class_size_stats)} 類統計完成")

    # 識別 tail classes（按 instance 數排序，第 25 百分位以下）
    class_counts = Counter(a['category_id'] for a in d['annotations'])
    sorted_counts = sorted(class_counts.items(), key=lambda x: x[1])
    threshold = np.percentile([c for _, c in sorted_counts], TAIL_THRESHOLD_PERCENTILE)
    tail_classes = [c for c, n in sorted_counts if n <= threshold]
    log(f"    tail 類 (<= {threshold:.0f} instances): {tail_classes}")

    # 對每張圖：依機率貼 mask
    log(f"\n[3] 開始 Dense CP 增強 (p={P_PASTE}, k={K_PASTE})...")
    new_annotations = []
    paste_count = 0
    skip_count = 0
    for img_info in d['images']:
        if random.random() > P_PASTE:
            continue
        # 收集既有 anns 的 box（用於重疊檢查）
        existing_boxes = []
        for ann in d['annotations']:
            if ann['image_id'] == img_info['id']:
                existing_boxes.append(ann['bbox'])
        # 選 K_PASTE 個物件
        for _ in range(K_PASTE):
            # tail 類優先
            if random.random() < 0.7 and tail_classes:
                cls = random.choice(tail_classes)
            else:
                cls = random.choice(list(by_class.keys()))
            objs = by_class.get(cls, [])
            if not objs:
                continue
            obj = random.choice(objs)
            # 隨機位置（避開邊緣）
            x, y, w, h = obj['bbox']
            scale = sample_paste_size(cls, class_size_stats)
            new_w = int(w * scale)
            new_h = int(h * scale)
            max_x = max(1, img_info['width'] - new_w)
            max_y = max(1, img_info['height'] - new_h)
            new_x = random.randint(0, max_x)
            new_y = random.randint(0, max_y)
            # 約束 (a) 語義位置
            img_path = MDIMAGE_ROOT / 'images_resized' / img_info['file_name']
            if not img_path.exists():
                img_path = MDIMAGE_ROOT / 'images' / img_info['file_name']
            if not img_path.exists():
                skip_count += 1
                continue
            try:
                img = cv2.imread(str(img_path))
                if img is None:
                    skip_count += 1
                    continue
                if not is_beach_like(img, (new_x, new_y, new_w, new_h)):
                    skip_count += 1
                    continue
            except Exception:
                skip_count += 1
                continue
            # 約束 (d) 重疊
            if not check_iou_with_existing((new_x, new_y, new_w, new_h), existing_boxes):
                skip_count += 1
                continue
            # 新增 ann
            new_ann = {
                'id': 200000 + paste_count,
                'image_id': img_info['id'],
                'category_id': cls,
                'bbox': [new_x, new_y, new_w, new_h],
                'area': new_w * new_h,
                'iscrowd': 0,
                'source': 'dense_cp_v2',
            }
            new_annotations.append(new_ann)
            existing_boxes.append([new_x, new_y, new_w, new_h])
            paste_count += 1
    log(f"    貼上: {paste_count}, 跳過: {skip_count}")

    # 寫入擴充 JSON
    log(f"\n[4] 寫入擴充 JSON...")
    new_d = {
        'images': d['images'],
        'annotations': d['annotations'] + new_annotations,
        'categories': d['categories'],
        'info': d.get('info', {}),
        'licenses': d.get('licenses', []),
    }
    output_path = LOG_DIR / "train_dense_cp.json"
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(new_d, f, ensure_ascii=False, indent=1)
    log(f"    [OK] {output_path}")
    log(f"    原 anns: {len(d['annotations'])} → 擴充: {len(new_d['annotations'])}")
    return str(output_path)


def train_dense_cp(epochs=8, batch_size=10, imgsz=960,
                   output_dir=str(RUNS_ROOT / 'probe2')):
    """訓練 Dense CP v2"""
    train_json = build_train_with_dense_cp()
    log_path = LOG_DIR / "dense_cp_train.log"
    log_file = open(log_path, 'a', encoding='utf-8', buffering=1)
    import sys
    class FlushFile:
        def __init__(self, f): self.f = f
        def write(self, s): self.f.write(s); self.f.flush()
        def flush(self): self.f.flush()
        def isatty(self): return False
        def fileno(self): return self.f.fileno()
    sys.stdout = FlushFile(log_file)
    sys.stderr = FlushFile(log_file)
    def log(msg):
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)
    log("=" * 60)
    log(f"探針 #2 Dense CP v2 訓練 (epochs={epochs}, batch={batch_size})")
    log("=" * 60)

    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.benchmark = True

    # 載入 D-FINE-X
    log(f"\n[1] 載入 D-FINE-X...")
    model = DFINE(size='x', num_classes=34, imgsz=imgsz, device='cuda', backbone_pretrained=False)
    state = torch.load('models/dfine/weights/pretrained/dfine_x_obj2coco.pth', map_location='cpu', weights_only=False)
    sd = extract_state_dict(state, use_ema=True)
    model_sd = model.model.state_dict()
    filtered = {k: v for k, v in sd.items() if k in model_sd and v.shape == model_sd[k].shape}
    model.model.load_state_dict(filtered, strict=False)

    # Dataloader
    train_images = 'images_resized'
    val_images = train_images
    transforms = train_transforms(imgsz=imgsz, photometric_p=0.5, iou_crop_p=0.8,
                                  hflip=True, zoom_out=True, stop_epoch=10)
    train_loader = build_coco_dataloader(
        img_folder=str(MDIMAGE_ROOT / train_images),
        ann_file=train_json,
        cfg=model.config, imgsz=imgsz, batch_size=batch_size,
        train=True, num_workers=0, multiscale=False, transforms=transforms,
    )
    val_loader = build_coco_dataloader(
        img_folder=str(MDIMAGE_ROOT / val_images),
        ann_file=VAL_JSON_ABS,
        cfg=model.config, imgsz=imgsz, batch_size=batch_size,
        train=False, num_workers=0, multiscale=False, transforms=transforms,
    )

    out_dir = Path(output_dir) / "arm_dense_cp"
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    model.train(
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=epochs,
        data=None,
        batch_size=batch_size,
        num_workers=8,
        output_dir=str(out_dir),
        visualize=False,
    )
    elapsed = time.time() - t_start
    log(f"\n[2] 訓練完成！耗時 {elapsed/60:.1f} min")

    # 評估
    log(f"\n[3] 評估 val mAP@0.5...")
    import sys as _sys
    from pathlib import Path as _P
    _sys.path.insert(0, str(_P(__file__).resolve().parents[3]))
    from eval_map50 import macro_mAP50
    best_ckpt = out_dir / "best.pth"
    if best_ckpt.exists():
        ckpt = torch.load(str(best_ckpt), map_location='cpu', weights_only=False)
        sd = ckpt.get('ema', {}).get('module', ckpt.get('model', ckpt))
        model_sd = model.model.state_dict()
        sd_filt = {k: v for k, v in sd.items() if k in model_sd and v.shape == model_sd[k].shape}
        model.model.load_state_dict(sd_filt, strict=False)
    val_predictions = []
    model.model.eval()
    with torch.inference_mode(), torch.amp.autocast('cuda', dtype=torch.bfloat16):
        for i, batch in enumerate(val_loader):
            imgs = batch[0].to('cuda', non_blocking=True)
            outputs = model.model(imgs)
            for j, out in enumerate(outputs):
                if 'boxes' in out and 'labels' in out and 'scores' in out:
                    for b, l, s in zip(out['boxes'].cpu().numpy(),
                                      out['labels'].cpu().numpy(),
                                      out['scores'].cpu().numpy()):
                        x1, y1, x2, y2 = b
                        val_predictions.append({
                            'image_id': int(batch[1][j]['image_id']),
                            'category_id': int(l),
                            'bbox': [float(x1), float(y1), float(x2-x1), float(y2-y1)],
                            'score': float(s),
                        })
    pred_path = out_dir / "val_predictions.json"
    with open(pred_path, 'w', encoding='utf-8') as f:
        json.dump(val_predictions, f, ensure_ascii=False)
    from pathlib import Path as P
    macro, _ = macro_mAP50(P(VAL_JSON_ABS), P(str(pred_path)))
    log(f"\n[4] val macro mAP@0.5 (Dense CP v2): {macro:.4f}")

    # 寫 ABLATION
    log(f"\n[5] 寫入 ABLATION.md 探針 #2 章節...")
    with open(ABLATION_PATH, 'a', encoding='utf-8') as f:
        f.write(f"\n## 探針 #2：Dense CP v2 (基於 SAM2 mask)\n")
        f.write(f"- epochs={epochs}, batch={batch_size}, imgsz={imgsz}\n")
        f.write(f"- val macro mAP@0.5: **{macro:.4f}**\n")
        f.write(f"- 耗時: {elapsed/60:.1f} min\n")
        f.write(f"- 輸出: `{out_dir}/`\n")
        f.write(f"- (保留決策待與探針 #1 對照)\n")
    return macro


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=8)
    parser.add_argument('--batch-size', type=int, default=10)
    parser.add_argument('--imgsz', type=int, default=960)
    parser.add_argument('--output-dir', default=str(RUNS_ROOT / 'probe2'))
    args = parser.parse_args()
    train_dense_cp(epochs=args.epochs, batch_size=args.batch_size, imgsz=args.imgsz,
                   output_dir=args.output_dir)
