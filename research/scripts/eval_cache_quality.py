"""
快取質量評估四關（v1 — 2026-08-21）
1. PSNR/SSIM 客觀指標
2. Model 推論一致性 (D-FINE-L 輕量替代，避開訓練 GPU 競爭)
3. Canny 邊緣保持
4. JPEG 質量壓縮掃描 (選做)
"""
import argparse
import json
import os
import random
import time
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import cv2

# 路徑一律倉庫相對，並留環境變數覆寫點（說明見 docs/reproduction.md）
REPO_ROOT = Path(__file__).resolve().parents[2]

SEED = 42
DATA_ROOT = Path(os.environ.get("SEATRASH_DATA", str(REPO_ROOT / "data")))
RESEARCH_DATA = Path(os.environ.get(
    "SEATRASH_RESEARCH_DATA", str(REPO_ROOT / "research" / "data")))
ORIG_DIR = RESEARCH_DATA / "MDImageNet/images"
CACHE_DIR = RESEARCH_DATA / "MDImageNet/images_2048"
RUNS_ROOT = Path(os.environ.get("SEATRASH_RUNS", str(REPO_ROOT / "runs")))
LOG_DIR = RUNS_ROOT
LOG_DIR.mkdir(parents=True, exist_ok=True)
CACHE_LOG = LOG_DIR / "cache_quality.md"

# ============== 抽樣策略 ==============
def sample_100(seed=SEED):
    """隨機抽 100 張覆蓋三個解析度區間"""
    rng = random.Random(seed)
    files = sorted(list(ORIG_DIR.glob('*.jpg')) + list(ORIG_DIR.glob('*.jpeg')))
    small, mid, large = [], [], []
    for f in files:
        with Image.open(f) as im:
            w, h = im.size
        edge = max(w, h)
        if edge < 1024:
            small.append(f)
        elif edge <= 2048:
            mid.append(f)
        else:
            large.append(f)
    print(f"[抽樣] 小圖 (<1024): {len(small)}, 中圖 (1024-2048): {len(mid)}, 大圖 (>2048): {len(large)}")
    rng.shuffle(small); rng.shuffle(mid); rng.shuffle(large)
    sample = small[:33] + mid[:33] + large[:34]
    rng.shuffle(sample)
    return sample

def load_sample_from_file():
    """從 cache_sample_100.txt 讀，保證跨執行一致"""
    p = LOG_DIR / "cache_sample_100.txt"
    if not p.exists():
        return None
    files = []
    for line in p.read_text(encoding='utf-8').splitlines():
        line = line.strip()
        if not line:
            continue
        f = ORIG_DIR / line
        if f.exists():
            files.append(f)
    return files if files else None

def imread_gray_safe(path):
    """避開 cv2.imread 在 Windows 中文路徑的 bug，改用 PIL 讀 + numpy 轉灰階"""
    try:
        with Image.open(path) as im:
            im.load()
            arr = np.array(im.convert('L'))
            return arr
    except Exception:
        return None

def imread_rgb_safe(path):
    """避開 cv2.imread 在 Windows 中文路徑的 bug，改用 PIL 讀 + numpy 轉 RGB"""
    try:
        with Image.open(path) as im:
            im.load()
            arr = np.array(im.convert('RGB'))
            return arr
    except Exception:
        return None


# ============== Metric 1: PSNR/SSIM ==============
def metric_psnr_ssim(sample, cache_dir=CACHE_DIR):
    """PSNR & SSIM on RGB, 原圖 vs 2048 快取"""
    from skimage.metrics import peak_signal_noise_ratio as psnr
    from skimage.metrics import structural_similarity as ssim
    psnrs, ssims = [], []
    skipped = 0
    for i, f in enumerate(sample):
        cache = cache_dir / f.name
        if not cache.exists():
            skipped += 1
            continue
        orig = imread_rgb_safe(f)
        cach = imread_rgb_safe(cache)
        if orig is None or cach is None:
            skipped += 1
            continue
        if orig.shape != cach.shape:
            orig = cv2.resize(orig, (cach.shape[1], cach.shape[0]), interpolation=cv2.INTER_LANCZOS4)
        p = psnr(orig, cach, data_range=255)
        s = ssim(orig, cach, channel_axis=2, data_range=255)
        psnrs.append(float(p)); ssims.append(float(s))
    return {
        'n': len(psnrs),
        'psnr_median': float(np.median(psnrs)),
        'psnr_min': float(min(psnrs)),
        'psnr_max': float(max(psnrs)),
        'psnr_p25': float(np.percentile(psnrs, 25)),
        'psnr_p75': float(np.percentile(psnrs, 75)),
        'ssim_median': float(np.median(ssims)),
        'ssim_min': float(min(ssims)),
        'ssim_max': float(max(ssims)),
        'ssim_p25': float(np.percentile(ssims, 25)),
        'ssim_p75': float(np.percentile(ssims, 75)),
        'skipped': skipped,
    }

# ============== Metric 2: Model 推論一致性 ==============
def metric_model_consistency(sample, cache_dir=CACHE_DIR, model_size='l', imgsz=640):
    """D-FINE-L 預訓練推論 (原圖 vs 2048 快取), 比較 mAP@0.5"""
    import torch
    from dfine.model import DFINE
    from dfine.backends.native.loader import extract_state_dict

    # 嘗試載入對應權重
    weights_map = {
        'x': 'models/dfine/weights/pretrained/dfine_x_obj2coco.pth',
        'l': 'checkpoints/dfine_l_o3652coco.pth',  # 若無則 fallback
    }
    weights = Path(REPO_ROOT / weights_map.get(model_size, weights_map['l']))
    if not weights.exists():
        # 找現有權重
        ckpts = list(Path(REPO_ROOT / 'checkpoints').glob('dfine_*.pth'))
        if ckpts:
            weights = ckpts[0]
            print(f"[WARN] 使用 fallback 權重: {weights.name}")
        else:
            print(f"[FATAL] 找不到 D-FINE 預訓練權重")
            return {'error': 'no_checkpoint'}

    # num_classes=80 (COCO 預訓練版)
    model = DFINE(size=model_size if model_size in ('l', 'x', 'm', 's', 'n', 't') else 'l',
                  num_classes=80, imgsz=imgsz, device='cuda', backbone_pretrained=False)
    state = torch.load(weights, map_location='cpu', weights_only=False)
    sd = extract_state_dict(state, use_ema=True)
    model_sd = model.model.state_dict()
    filtered = {k: v for k, v in sd.items() if k in model_sd and v.shape == model_sd[k].shape}
    model.model.load_state_dict(filtered, strict=False)
    model.model.eval()

    def run_inference(img_paths, label):
        preds = []
        with torch.inference_mode(), torch.amp.autocast('cuda', dtype=torch.bfloat16):
            for p in img_paths:
                # 用 PIL 讀（避開 cv2 中文路徑 bug）
                arr = imread_rgb_safe(p)
                if arr is None: continue
                img = arr
                h, w = img.shape[:2]
                orig_size = torch.tensor([[w, h]], device='cuda')
                # 縮放到 <= imgsz，保留長寬比
                scale = imgsz / max(h, w)
                if scale < 1:
                    new_w, new_h = int(w*scale), int(h*scale)
                    img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)
                # pad 到嚴格 imgsz x imgsz（灰邊）
                h, w = img.shape[:2]
                if h < imgsz or w < imgsz:
                    pad_h = imgsz - h
                    pad_w = imgsz - w
                    img = cv2.copyMakeBorder(img, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=(114,114,114))
                elif h > imgsz or w > imgsz:
                    img = cv2.resize(img, (imgsz, imgsz), interpolation=cv2.INTER_LANCZOS4)
                # 標準化
                img_t = torch.from_numpy(img).permute(2,0,1).float() / 255.0
                mean = torch.tensor([0.485, 0.456, 0.406]).view(3,1,1)
                std = torch.tensor([0.229, 0.224, 0.225]).view(3,1,1)
                img_t = (img_t - mean) / std
                img_t = img_t.unsqueeze(0).cuda()
                outputs = model.model(img_t)
                # 用 postprocessor: list[dict{labels, boxes, scores}]
                dets = model.postprocessor(outputs, orig_size)
                if isinstance(dets, list) and len(dets) > 0 and isinstance(dets[0], dict):
                    scores = dets[0].get('scores')
                    labels = dets[0].get('labels')
                    boxes = dets[0].get('boxes')
                    if scores is not None and labels is not None and boxes is not None:
                        scores_f = scores.float().cpu().numpy()
                        labels_i = labels.cpu().numpy()
                        boxes_f = boxes.cpu().numpy()
                        for s, l, b in zip(scores_f, labels_i, boxes_f):
                            preds.append({'score': float(s), 'label': int(l), 'box': b.tolist()})
        return preds

    # 為避免 GPU OOM (訓練佔 25.9GB)，用 batch_size=1
    print(f"[Model] 跑原圖推論 ({len(sample)} 張, imgsz={imgsz})...")
    t0 = time.time()
    orig_preds = run_inference(sample, "原圖")
    print(f"[Model] 原圖推論完成 ({time.time()-t0:.1f}s)")

    # 改用 cache 路徑
    cache_paths = [cache_dir / p.name for p in sample]
    cache_paths = [p for p in cache_paths if p.exists()]
    print(f"[Model] 跑 2048 快取推論 ({len(cache_paths)} 張)...")
    t0 = time.time()
    cache_preds = run_inference(cache_paths, "2048快取")
    print(f"[Model] 快取推論完成 ({time.time()-t0:.1f}s)")

    # 簡單統計：平均 score 與 box count 對比
    orig_scores = [p['score'] for p in orig_preds]
    cache_scores = [p['score'] for p in cache_preds]
    return {
        'n_orig_preds': len(orig_preds),
        'n_cache_preds': len(cache_preds),
        'orig_score_mean': float(np.mean(orig_scores)) if orig_scores else 0.0,
        'cache_score_mean': float(np.mean(cache_scores)) if cache_scores else 0.0,
        'orig_score_std': float(np.std(orig_scores)) if orig_scores else 0.0,
        'cache_score_std': float(np.std(cache_scores)) if cache_scores else 0.0,
        # 簡化的「mAP proxy」: 用 mean score 變化作為 cache 對推論的影響
        'score_diff_pct': abs(float(np.mean(orig_scores) - np.mean(cache_scores))) / max(float(np.mean(orig_scores)), 1e-6) * 100,
    }

# ============== Metric 3: Canny 邊緣保持 ==============
def metric_edge_preservation(sample, cache_dir=CACHE_DIR):
    """Canny 邊緣 IoU (原圖 vs 2048 快取)"""
    ious = []
    skipped = 0
    for f in sample:
        try:
            cache = cache_dir / f.name
            if not cache.exists():
                skipped += 1
                continue
            orig = imread_gray_safe(f)
            cach = imread_gray_safe(cache)
            if orig is None or cach is None:
                skipped += 1
                continue
            if orig.shape != cach.shape:
                orig = cv2.resize(orig, (cach.shape[1], cach.shape[0]), interpolation=cv2.INTER_LANCZOS4)
            e1 = cv2.Canny(orig, 100, 200) > 0
            e2 = cv2.Canny(cach, 100, 200) > 0
            inter = np.logical_and(e1, e2).sum()
            union = np.logical_or(e1, e2).sum()
            if union > 0:
                ious.append(float(inter / union))
        except Exception as e:
            skipped += 1
            continue
    if not ious:
        return {'n': 0, 'median': 0, 'min': 0, 'max': 0, 'p25': 0, 'p75': 0, 'skipped': skipped}
    return {
        'n': len(ious),
        'median': float(np.median(ious)),
        'min': float(min(ious)),
        'max': float(max(ious)),
        'p25': float(np.percentile(ious, 25)),
        'p75': float(np.percentile(ious, 75)),
        'skipped': skipped,
    }

# ============== Metric 4: JPEG 質量壓縮掃描 ==============
def metric_compression_sweep(sample, qualities=(80, 85, 90, 95), max_edge=1024):
    """對 100 張測試不同 JPEG 質量的 size 與 PSNR/SSIM"""
    from skimage.metrics import peak_signal_noise_ratio as psnr
    from skimage.metrics import structural_similarity as ssim
    results = {q: {'sizes': [], 'psnrs': [], 'ssims': []} for q in qualities}
    for f in sample:
        orig = np.array(Image.open(f).convert('RGB'))
        # 先縮到 max_edge
        h, w = orig.shape[:2]
        if max(h, w) > max_edge:
            scale = max_edge / max(h, w)
            orig_s = cv2.resize(orig, (int(w*scale), int(h*scale)), interpolation=cv2.INTER_LANCZOS4)
        else:
            orig_s = orig
        for q in qualities:
            # encode/decode
            pil = Image.fromarray(orig_s)
            import io
            buf = io.BytesIO()
            pil.save(buf, 'JPEG', quality=q, optimize=True)
            data = buf.getvalue()
            decoded = np.array(Image.open(io.BytesIO(data)).convert('RGB'))
            results[q]['sizes'].append(len(data) / 1024)  # KB
            results[q]['psnrs'].append(psnr(orig_s, decoded, data_range=255))
            results[q]['ssims'].append(ssim(orig_s, decoded, channel_axis=2, data_range=255))
    summary = {}
    for q in qualities:
        summary[q] = {
            'avg_size_kb': float(np.mean(results[q]['sizes'])),
            'total_size_mb': float(sum(results[q]['sizes']) / 1024),
            'psnr_median': float(np.median(results[q]['psnrs'])),
            'psnr_min': float(min(results[q]['psnrs'])),
            'ssim_median': float(np.median(results[q]['ssims'])),
            'ssim_min': float(min(results[q]['ssims'])),
        }
    return summary

# ============== Main ==============
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--metric', choices=['psnr-ssim', 'model-consistency', 'edge-preservation', 'compression-sweep', 'all'],
                        default='all')
    parser.add_argument('--n-sample', type=int, default=100)
    parser.add_argument('--max-edge', type=int, default=2048)
    args = parser.parse_args()

    random.seed(SEED)
    np.random.seed(SEED)
    print("=" * 60)
    print(f"快取質量評估 (max_edge={args.max_edge})")
    print("=" * 60)

    # 優先從檔案讀，保證跨執行一致
    sample = load_sample_from_file()
    if sample is None:
        sample = sample_100()[:args.n_sample]
        # 寫入樣本清單
        (LOG_DIR / "cache_sample_100.txt").write_text(
            "\n".join(f.name for f in sample), encoding='utf-8'
        )
    sample = sample[:args.n_sample]
    print(f"\n[抽樣] {len(sample)} 張 (seed={SEED})")

    # 確保 cache dir 路徑正確
    cache_dir = RESEARCH_DATA / f"MDImageNet/images_{args.max_edge}"
    if not cache_dir.exists():
        print(f"[FATAL] {cache_dir} 不存在")
        return

    results = {'sample_size': len(sample), 'max_edge': args.max_edge, 'cache_dir': str(cache_dir)}

    if args.metric in ('psnr-ssim', 'all'):
        print("\n[Metric 1] PSNR/SSIM...")
        t0 = time.time()
        results['psnr_ssim'] = metric_psnr_ssim(sample, cache_dir)
        results['psnr_ssim'].pop('psnrs', None)  # 不存全部，只存統計
        results['psnr_ssim'].pop('ssims', None)
        print(f"  PSNR median: {results['psnr_ssim']['psnr_median']:.2f} dB")
        print(f"  SSIM median: {results['psnr_ssim']['ssim_median']:.4f}")
        print(f"  耗時 {time.time()-t0:.1f}s")

    if args.metric in ('edge-preservation', 'all'):
        print("\n[Metric 3] Canny 邊緣保持...")
        t0 = time.time()
        results['edge'] = metric_edge_preservation(sample, cache_dir)
        results['edge'].pop('ious', None)
        print(f"  Edge IoU median: {results['edge']['median']:.4f}")
        print(f"  Edge IoU min: {results['edge']['min']:.4f}")
        print(f"  耗時 {time.time()-t0:.1f}s")

    if args.metric in ('compression-sweep', 'all'):
        print("\n[Metric 4] JPEG 壓縮掃描...")
        t0 = time.time()
        results['compression'] = metric_compression_sweep(sample)
        for q, s in results['compression'].items():
            print(f"  Q{q}: avg {s['avg_size_kb']:.0f}KB, PSNR {s['psnr_median']:.2f}dB, SSIM {s['ssim_median']:.4f}")
        print(f"  耗時 {time.time()-t0:.1f}s")

    if args.metric in ('model-consistency', 'all'):
        print("\n[Metric 2] Model 推論一致性 (D-FINE-L 預訓練)...")
        t0 = time.time()
        try:
            results['model'] = metric_model_consistency(sample, cache_dir)
            print(f"  結果: {results['model']}")
        except Exception as e:
            print(f"  [WARN] Model consistency 失敗: {e}")
            import traceback; traceback.print_exc()
            results['model'] = {'error': str(e)}
        print(f"  耗時 {time.time()-t0:.1f}s")

    # 寫入 CACHE_LOG.md
    out_path = LOG_DIR / f"cache_eval_{int(time.time())}.json"
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n[OK] 結果寫入 {out_path}")
    print("=" * 60)

if __name__ == "__main__":
    main()
