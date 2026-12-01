"""
Phase 1 探針 #5: NegCopyPaste (硬負樣本貼上)
- 從探針 #1 epoch 2 的 val_predictions 收集 false positive
  (conf >= 0.5, IoU < 0.1 with any GT)
- 切出 FP 背景區塊
- 下一 epoch 以 p=0.2 貼入訓練影像作為 hard negative
- 確定性：seed=42
- 觸發時機：探針 #4 RFS 完成後立即啟動
- 保留條件：Δ mAP@0.5 ≥ +0.3%
"""
import argparse
import json
import os
import random
import time
from collections import defaultdict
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
ABLATION_PATH = REPO_ROOT / "research/ABLATION.md"
LOG_DIR = RUNS_ROOT / "probe5_logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

# NegCopyPaste 參數
P_PASTE = 0.2  # 每張訓練影像觸發 NegCP 機率
K_PASTE = 2    # 每張最多貼幾個 hard negative
CONF_THRESHOLD = 0.5
IOU_THRESHOLD = 0.1
FP_SOURCE = str(RUNS_ROOT / "probe1/arm_A/val_predictions.json")  # 預設從 arm_A epoch N 收集


def collect_false_positives(pred_json_path, gt_json_path, conf_th=CONF_THRESHOLD, iou_th=IOU_THRESHOLD):
    """
    收集 conf >= conf_th 且與所有 GT IoU < iou_th 的預測框
    返回 list of {image_id, category_id, bbox, score, cropped_image}
    """
    with open(pred_json_path, encoding='utf-8') as f:
        preds = json.load(f)
    with open(gt_json_path, encoding='utf-8') as f:
        gt = json.load(f)
    # 建立 gt by image
    gt_by_img = defaultdict(list)
    for ann in gt['annotations']:
        gt_by_img[ann['image_id']].append(ann['bbox'])
    # 建立 image_id -> file_name
    img_id_to_name = {im['id']: im['file_name'] for im in gt['images']}
    img_id_to_size = {im['id']: (im['width'], im['height']) for im in gt['images']}
    # 篩選 FP
    fps = []
    for p in preds:
        if p['score'] < conf_th:
            continue
        ious = []
        for gt_bbox in gt_by_img.get(p['image_id'], []):
            iou = compute_iou(p['bbox'], gt_bbox)
            ious.append(iou)
        if not ious or max(ious) < iou_th:
            fps.append(p)
    print(f"[收集] {len(preds)} preds → {len(fps)} FP (conf>={conf_th}, IoU<{iou_th})")
    return fps


def compute_iou(b1, b2):
    """b1, b2 = [x, y, w, h]"""
    x1, y1, w1, h1 = b1
    x2, y2, w2, h2 = b2
    ix1 = max(x1, x2); iy1 = max(y1, y2)
    ix2 = min(x1 + w1, x2 + w2); iy2 = min(y1 + h1, y2 + h2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    return inter / (w1 * h1 + w2 * h2 - inter)


def crop_fp_regions(fps, img_root, output_dir):
    """切出 FP 區塊並存檔"""
    output_dir.mkdir(parents=True, exist_ok=True)
    cropped = []
    for i, fp in enumerate(fps):
        img_id = fp['image_id']
        # 找原圖
        with open(VAL_JSON_ABS, encoding='utf-8') as f:
            val = json.load(f)
        file_name = None
        for im in val['images']:
            if im['id'] == img_id:
                file_name = im['file_name']
                break
        if not file_name:
            continue
        # 嘗試從 images_resized 或原圖讀
        for subdir in ['images_resized', 'images']:
            p = img_root / subdir / file_name
            if p.exists():
                break
        else:
            continue
        img = cv2.imread(str(p))
        if img is None:
            continue
        x, y, w, h = [int(v) for v in fp['bbox']]
        x2, y2 = min(x + w, img.shape[1]), min(y + h, img.shape[0])
        crop = img[y:y2, x:x2]
        if crop.size == 0 or crop.shape[0] < 8 or crop.shape[1] < 8:
            continue
        # 存
        out_path = output_dir / f"fp_{i:05d}_cat{fp['category_id']}.jpg"
        cv2.imwrite(str(out_path), crop, [cv2.IMWRITE_JPEG_QUALITY, 90])
        cropped.append({
            'path': str(out_path),
            'category_id': fp['category_id'],
            'score': fp['score'],
            'orig_bbox': fp['bbox'],
            'orig_image_id': img_id,
        })
    return cropped


def build_train_with_neg_cp(fp_crops):
    """
    生成擴充後的 COCO JSON with NegCopyPaste
    - 對每張訓練圖，p=P_PASTE 機率貼 K_PASTE 個 FP crop
    - 標記 source='neg_copypaste', category_id=-1 (或與原類別相同)
    - 輸出 train_neg_cp.json
    """
    random.seed(SEED)
    np.random.seed(SEED)
    with open(TRAIN_JSON_ABS, encoding='utf-8') as f:
        d = json.load(f)
    new_anns = []
    next_ann_id = 300000
    for img_info in d['images']:
        if random.random() > P_PASTE:
            continue
        # 隨機選 K 個 FP crop
        for _ in range(K_PASTE):
            if not fp_crops:
                continue
            fp = random.choice(fp_crops)
            # 隨機位置
            crop_img = cv2.imread(fp['path'])
            if crop_img is None:
                continue
            ch, cw = crop_img.shape[:2]
            max_x = max(1, img_info['width'] - cw)
            max_y = max(1, img_info['height'] - ch)
            new_x = random.randint(0, max_x)
            new_y = random.randint(0, max_y)
            # 加為新 ann (但類別保持 -1 表示 hard negative，不參與正常 loss)
            new_anns.append({
                'id': next_ann_id,
                'image_id': img_info['id'],
                'category_id': -1,  # 標記為 hard negative
                'bbox': [new_x, new_y, cw, ch],
                'area': cw * ch,
                'iscrowd': 0,
                'source': 'neg_copypaste',
                'orig_fp_category': fp['category_id'],
                'fp_score': fp['score'],
            })
            next_ann_id += 1

    new_d = {
        'images': d['images'],
        'annotations': d['annotations'] + new_anns,
        'categories': d['categories'],
        'info': d.get('info', {}),
        'licenses': d.get('licenses', []),
    }
    output_path = LOG_DIR / "train_neg_cp.json"
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(new_d, f, ensure_ascii=False, indent=1)
    print(f"[NegCP] 寫入 {output_path}，新增 {len(new_anns)} hard negatives")
    return str(output_path)


def train_neg_cp(epochs=8, batch_size=10, imgsz=960,
                 fp_source=FP_SOURCE,
                 output_dir=str(RUNS_ROOT / 'probe5')):
    """訓練 NegCopyPaste"""
    log_path = LOG_DIR / "neg_cp_train.log"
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
    log(f"探針 #5 NegCopyPaste 訓練 (epochs={epochs}, batch={batch_size})")
    log("=" * 60)

    # Step 1: 收集 FP
    log(f"\n[1] 收集 FP from {fp_source}...")
    if not Path(fp_source).exists():
        log(f"    [FATAL] {fp_source} 不存在，請先完成探針 #1 訓練")
        return
    fps = collect_false_positives(fp_source, VAL_JSON_ABS)
    # Step 2: 切出 FP 區塊
    log(f"\n[2] 切出 FP 區塊...")
    fp_dir = LOG_DIR / "fp_crops"
    fp_crops = crop_fp_regions(fps, MDIMAGE_ROOT, fp_dir)
    log(f"    切出 {len(fp_crops)} 個 FP crop")
    # Step 3: 構建 NegCP 訓練集
    log(f"\n[3] 構建 NegCP 訓練集 (p={P_PASTE}, k={K_PASTE})...")
    train_json = build_train_with_neg_cp(fp_crops)

    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.benchmark = True

    # 載入 D-FINE-X
    log(f"\n[4] 載入 D-FINE-X...")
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

    out_dir = Path(output_dir) / "arm_neg_cp"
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
    log(f"\n[5] 訓練完成！耗時 {elapsed/60:.1f} min")

    # 評估
    log(f"\n[6] 評估 val mAP@0.5...")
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
    log(f"\n[7] val macro mAP@0.5 (NegCopyPaste): {macro:.4f}")

    log(f"\n[8] 寫入 ABLATION.md 探針 #5 章節...")
    with open(ABLATION_PATH, 'a', encoding='utf-8') as f:
        f.write(f"\n## 探針 #5：NegCopyPaste\n")
        f.write(f"- epochs={epochs}, batch={batch_size}, imgsz={imgsz}\n")
        f.write(f"- FP 來源: {fp_source} ({len(fps)} FP, {len(fp_crops)} crops)\n")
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
    parser.add_argument('--fp-source', default=FP_SOURCE)
    parser.add_argument('--output-dir', default=str(RUNS_ROOT / 'probe5'))
    args = parser.parse_args()
    train_neg_cp(epochs=args.epochs, batch_size=args.batch_size, imgsz=args.imgsz,
                 fp_source=args.fp_source, output_dir=args.output_dir)
