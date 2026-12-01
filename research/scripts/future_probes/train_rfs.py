"""
Phase 1 探針 #4: RFS (Repeat Factor Sampling)
- 目的：對長尾類提高取樣頻率，平衡訓練
- 公式：r_c = max(1, sqrt(t / f_c))，t=0.001
- f_c = 每類 instance 數 / 總 instance 數
- 對 r_c > 1 的類，重複取樣該類所在影像
- 與探針 #1 selective_enhance 結果無關，可獨立測試
- 保留條件：Δ mAP@0.5 ≥ +0.3%
- 確定性：seed=42

基於 D-FINE Python API + 探針 #1 三臂訓練結果
"""
import argparse
import json
import math
import os
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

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

# ============ 設定 ============
SEED = 42
DATA_ROOT = Path(os.environ.get("SEATRASH_DATA", str(REPO_ROOT / "data")))
RESEARCH_DATA = Path(os.environ.get(
    "SEATRASH_RESEARCH_DATA", str(REPO_ROOT / "research" / "data")))
MDIMAGE_ROOT = RESEARCH_DATA / "MDImageNet"
TRAIN_JSON_ABS = str(RESEARCH_DATA / "unified/mdimagenet_train.json")
VAL_JSON_ABS = str(RESEARCH_DATA / "unified/mdimagenet_val.json")
ABLATION_PATH = REPO_ROOT / "research/ABLATION.md"
LOG_DIR = RUNS_ROOT / "probe4_logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

# ============ RFS 參數 ============
DEFAULT_TAU = 0.001  # threshold for repeat factor (default 0.001 per v6.1)

# ============ RFS 核心 ============
def compute_repeat_factors(class_freq, tau=DEFAULT_TAU):
    """
    f_c = class_freq[c] / total_instances
    r_c = max(1, sqrt(tau / f_c))
    Returns: dict {class_id: repeat_factor}
    """
    total = sum(class_freq.values())
    rfs = {}
    for c, n in class_freq.items():
        f_c = n / total
        r_c = max(1.0, math.sqrt(tau / max(f_c, 1e-10)))
        rfs[c] = r_c
    return rfs

def apply_rfs_to_dataset(coco_json, repeat_factors, seed=SEED):
    """
    對 coco_json 計算每張影像的 repeat factor
    r_img = max(r_c for c in image's classes)
    Returns: list of (image_id, repeat_count)
    """
    with open(coco_json, encoding='utf-8') as f:
        d = json.load(f)
    # image_id -> set of class_ids in that image
    img_to_classes = defaultdict(set)
    for ann in d['annotations']:
        img_to_classes[ann['image_id']].add(ann['category_id'])
    # 每張影像的 repeat factor
    img_repeats = []
    for img_id, classes in img_to_classes.items():
        r_img = max(repeat_factors.get(c, 1.0) for c in classes)
        repeat_count = int(round(r_img))
        img_repeats.append((img_id, repeat_count))
    return img_repeats, d

def oversample_dataset_json(coco_json, img_repeats, output_path, seed=SEED):
    """
    根據 img_repeats 複製影像 entry 與 ann 來擴充 dataset
    重複影像會得到新的 image_id
    """
    with open(coco_json, encoding='utf-8') as f:
        d = json.load(f)
    rng = random.Random(seed)

    # 建立 image_id -> image dict
    img_id_to_img = {im['id']: im for im in d['images']}
    # 建立 image_id -> [ann] 列表
    img_id_to_anns = defaultdict(list)
    for ann in d['annotations']:
        img_id_to_anns[ann['image_id']].append(ann)

    new_images = []
    new_annotations = []
    max_img_id = max(im['id'] for im in d['images'])
    max_ann_id = max(a['id'] for a in d['annotations'])

    for img_id, repeat_count in img_repeats:
        orig_img = img_id_to_img[img_id]
        orig_anns = img_id_to_anns[img_id]
        for copy_idx in range(repeat_count):
            if copy_idx == 0:
                # 第一次保留原 id
                new_images.append(dict(orig_img))
                new_annotations.extend([dict(a) for a in orig_anns])
            else:
                # 後續複製建立新 id
                max_img_id += 1
                new_img = dict(orig_img)
                new_img['id'] = max_img_id
                # 標記副本（除錯用）
                new_img['file_name'] = orig_img['file_name']  # 同一檔案
                new_images.append(new_img)
                for ann in orig_anns:
                    max_ann_id += 1
                    new_ann = dict(ann)
                    new_ann['id'] = max_ann_id
                    new_ann['image_id'] = max_img_id
                    new_annotations.append(new_ann)

    rng.shuffle(new_annotations)
    rng.shuffle(new_images)

    new_d = {
        'images': new_images,
        'annotations': new_annotations,
        'categories': d['categories'],
        'info': d.get('info', {}),
        'licenses': d.get('licenses', []),
    }
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(new_d, f, ensure_ascii=False, indent=1)
    return len(new_images), len(new_annotations)

# ============ 訓練主程式 ============
def train_rfs(epochs: int = 8, batch_size: int = 10, imgsz: int = 960,
              tau: float = DEFAULT_TAU, output_dir: str = str(RUNS_ROOT / 'probe4')):
    """RFS 探針訓練"""
    log_path = LOG_DIR / "rfs_train.log"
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

    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.benchmark = True

    log("=" * 60)
    log(f"探針 #4 RFS 訓練 (epochs={epochs}, batch={batch_size}, imgsz={imgsz}, tau={tau})")
    log("=" * 60)

    # Step 1: 載入 train anns 統計類別頻率
    log("\n[1] 統計類別頻率...")
    with open(TRAIN_JSON_ABS, encoding='utf-8') as f:
        d = json.load(f)
    class_freq = Counter(a['category_id'] for a in d['annotations'])
    log(f"    總 instance: {sum(class_freq.values())}, 類別: {len(class_freq)}")
    log(f"    頻率範圍: min={min(class_freq.values())}, max={max(class_freq.values())}")

    # Step 2: 計算 repeat factors
    log(f"\n[2] 計算 repeat factors (tau={tau})...")
    rfs = compute_repeat_factors(class_freq, tau=tau)
    log(f"    r_c 分佈: min={min(rfs.values()):.2f}, max={max(rfs.values()):.2f}")
    over_sampled_classes = [c for c, r in rfs.items() if r > 1.0]
    log(f"    過取樣類別 ({len(over_sampled_classes)}/34): {over_sampled_classes}")

    # Step 3: 應用 RFS，生成擴充後的 COCO JSON
    log("\n[3] 應用 RFS 到訓練集...")
    img_repeats, _ = apply_rfs_to_dataset(TRAIN_JSON_ABS, rfs)
    expanded_json = LOG_DIR / f"train_rfs_tau{tau}.json"
    n_imgs, n_anns = oversample_dataset_json(TRAIN_JSON_ABS, img_repeats, expanded_json)
    orig_n = len(d['images'])
    log(f"    原影像: {orig_n} → 擴充: {n_imgs} ({n_imgs/orig_n:.2f}x)")
    log(f"    原 anns: {sum(class_freq.values())} → 擴充: {n_anns} ({n_anns/sum(class_freq.values()):.2f}x)")
    log(f"    寫入 {expanded_json}")

    # Step 4: 載入 D-FINE-X
    log(f"\n[4] 載入 D-FINE-X...")
    model = DFINE(size='x', num_classes=34, imgsz=imgsz, device='cuda', backbone_pretrained=False)
    state = torch.load('models/dfine/weights/pretrained/dfine_x_obj2coco.pth', map_location='cpu', weights_only=False)
    sd = extract_state_dict(state, use_ema=True)
    model_sd = model.model.state_dict()
    filtered = {k: v for k, v in sd.items() if k in model_sd and v.shape == model_sd[k].shape}
    model.model.load_state_dict(filtered, strict=False)
    log(f"    loaded={len(filtered)}/{len(sd)} keys")

    # Step 5: 建 dataloader (使用擴充後的 JSON)
    log(f"\n[5] 建 dataloader (imgsz={imgsz}, batch={batch_size}, multiscale=False)...")
    train_images = 'images_resized' if (MDIMAGE_ROOT / 'images_resized').exists() else 'images'
    val_images = train_images
    transforms = train_transforms(imgsz=imgsz, photometric_p=0.5, iou_crop_p=0.8,
                                  hflip=True, zoom_out=True, stop_epoch=10)
    train_loader = build_coco_dataloader(
        img_folder=str(MDIMAGE_ROOT / train_images),
        ann_file=str(expanded_json),
        cfg=model.config, imgsz=imgsz, batch_size=batch_size,
        train=True, num_workers=0, multiscale=False, transforms=transforms,
    )
    val_loader = build_coco_dataloader(
        img_folder=str(MDIMAGE_ROOT / val_images),
        ann_file=VAL_JSON_ABS,
        cfg=model.config, imgsz=imgsz, batch_size=batch_size,
        train=False, num_workers=0, multiscale=False, transforms=transforms,
    )
    log(f"    train batches: {len(train_loader)}, val batches: {len(val_loader) if val_loader else 0}")

    # Step 6: 訓練
    log(f"\n[6] 訓練 {epochs} epoch (使用 RFS 擴充資料集)...")
    out_dir = Path(output_dir) / "arm_rfs"
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    try:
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
    except Exception as e:
        log(f"    [ERR] 訓練失敗: {type(e).__name__}: {e}")
        import traceback
        log(traceback.format_exc())
        raise
    elapsed = time.time() - t_start
    log(f"\n[7] 訓練完成！耗時 {elapsed/60:.1f} min")
    log(f"    output: {out_dir}")

    # Step 7: 評估 val
    log(f"\n[8] 評估 val mAP@0.5...")
    import sys as _sys
    from pathlib import Path as _P
    _sys.path.insert(0, str(_P(__file__).resolve().parents[3]))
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
                    boxes = out['boxes']; labels = out['labels']; scores = out['scores']
                    image_id = batch[1][j]['image_id']
                    for b, l, s in zip(boxes.cpu().numpy(), labels.cpu().numpy(), scores.cpu().numpy()):
                        x1, y1, x2, y2 = b
                        val_predictions.append({
                            'image_id': int(image_id),
                            'category_id': int(l),
                            'bbox': [float(x1), float(y1), float(x2-x1), float(y2-y1)],
                            'score': float(s),
                        })

    pred_path = out_dir / "val_predictions.json"
    with open(pred_path, 'w', encoding='utf-8') as f:
        json.dump(val_predictions, f, ensure_ascii=False)
    log(f"    [OK] {len(val_predictions)} predictions -> {pred_path}")

    from pathlib import Path as P
    macro, _ = macro_mAP50(P(VAL_JSON_ABS), P(str(pred_path)))
    log(f"\n[9] val macro mAP@0.5 (RFS): {macro:.4f}")

    log(f"\n[10] 寫入 ABLATION.md 探針 #4 章節...")
    write_ablation_rfs(macro, n_imgs, n_anns, rfs, epochs, elapsed, out_dir)
    log(f"    [OK] ABLATION.md 更新")
    log(f"=== 探針 #4 完成 ===\n")

    return macro

def write_ablation_rfs(macro, n_imgs, n_anns, rfs, epochs, elapsed, out_dir):
    """寫入 ABLATION.md 探針 #4 章節"""
    lines = []
    lines.append(f"\n## 探針 #4：RFS (Repeat Factor Sampling)")
    lines.append(f"\n### 配置")
    lines.append(f"- tau: 0.001")
    lines.append(f"- formula: r_c = max(1, sqrt(tau / f_c))")
    lines.append(f"- 訓練資料擴充: {n_imgs} 影像, {n_anns} anns")
    lines.append(f"- epochs={epochs}, batch=10, imgsz=960")
    lines.append(f"- 預訓練: D-FINE-X obj2coco")
    lines.append(f"- 耗時: {elapsed/60:.1f} min")
    lines.append(f"- 輸出: `{out_dir}/`")
    lines.append(f"\n### 結果")
    lines.append(f"- val macro mAP@0.5 (RFS): **{macro:.4f}**")
    lines.append(f"\n### 保留決策")
    lines.append(f"（待與探針 #1 對照決定）")
    lines.append(f"\n### Repeat Factors 統計")
    sorted_rfs = sorted(rfs.items(), key=lambda x: -x[1])
    lines.append("| 類別 | repeat factor |")
    lines.append("|------|---------------|")
    for c, r in sorted_rfs[:10]:
        lines.append(f"| id {c} | {r:.2f} |")
    lines.append("...")
    for c, r in sorted_rfs[-10:]:
        lines.append(f"| id {c} | {r:.2f} |")
    with open(ABLATION_PATH, 'a', encoding='utf-8') as f:
        f.write("\n".join(lines) + "\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=8)
    parser.add_argument('--batch-size', type=int, default=10)
    parser.add_argument('--imgsz', type=int, default=960)
    parser.add_argument('--tau', type=float, default=DEFAULT_TAU,
                        help='RFS threshold (default 0.001 per v6.1 spec)')
    parser.add_argument('--seed', type=int, default=SEED)
    parser.add_argument('--output-dir', default=str(RUNS_ROOT / 'probe4'))
    args = parser.parse_args()
    train_rfs(epochs=args.epochs, batch_size=args.batch_size, imgsz=args.imgsz,
              tau=args.tau, output_dir=args.output_dir)
