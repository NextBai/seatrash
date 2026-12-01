"""
預先離線做 D-FINE 完整 augmentation 預計算 (v4 — 最高品質，D-FINE 精確對齊)
- 每張影像預先生成 8 個變體：
  v0: base (no aug)
  v1: hflip
  v2-v6: photometric 5 變體 (D-FINE 精確參數)
  v7: photometric + hflip
- 變體為 JPEG Q95 @ max_edge=960 (最高品質)
- D-FINE 預設參數精確對齊：
  brightness (0.875, 1.125), contrast (0.5, 1.5), saturation (0.5, 1.5), hue (-0.05, 0.05)
  p=0.5 每個操作獨立
- 變體可跨 epoch/arms/probes 覆用
- 確定性：seed=42
- Worker lazy load (LRU cache 300 imgs/worker)
- 不預載 42GB 影像，避免 OOM
- IoUCrop + ZoomOut 仍 on-the-fly（隨機性高、單 image 成本低）
"""
import argparse
import json
import os
import random
import time
from collections import defaultdict, OrderedDict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageEnhance

# 路徑一律倉庫相對，並留環境變數覆寫點（說明見 docs/reproduction.md）
REPO_ROOT = Path(__file__).resolve().parents[2]

SEED = 42
DATA_ROOT = Path(os.environ.get("SEATRASH_DATA", str(REPO_ROOT / "data")))
RESEARCH_DATA = Path(os.environ.get(
    "SEATRASH_RESEARCH_DATA", str(REPO_ROOT / "research" / "data")))
MDIMAGE = RESEARCH_DATA / "MDImageNet"
SRC_DIR = MDIMAGE / "images_resized"
TRAIN_JSON = RESEARCH_DATA / "unified/mdimagenet_train.json"
OUT_DIR = MDIMAGE / "images_augmented"
OUT_TRAIN_JSON = RESEARCH_DATA / "unified/mdimagenet_train_augmented.json"
QUALITY = 95  # 最高品質
MAX_EDGE = 960

# 變體配置（D-FINE 精確對齊）
N_PHOTOMETRIC = 5  # 5 個 photometric 變體
# 變體索引：0=base, 1=hflip, 2-6=photo, 7=photo+hflip
# 總計 8 個變體/張

# D-FINE 預設 photometric 參數
BRIGHTNESS_RANGE = (0.875, 1.125)  # ±12.5%
CONTRAST_RANGE = (0.5, 1.5)
SATURATION_RANGE = (0.5, 1.5)
HUE_RANGE = (-0.05, 0.05)  # ±5%
PHOTOMETRIC_P = 0.5  # 每個操作 50% 機率

# ID hash
def make_variant_id(orig_img_id, variant_idx):
    return (orig_img_id << 4) | variant_idx


class LRUCache:
    def __init__(self, capacity=300):
        self.cap = capacity
        self.cache = OrderedDict()
    def get(self, key):
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        return None
    def put(self, key, val):
        if key in self.cache:
            self.cache.move_to_end(key)
        self.cache[key] = val
        if len(self.cache) > self.cap:
            self.cache.popitem(last=False)


def photometric_augment_dfine(img_arr: np.ndarray, seed: int, p: float = PHOTOMETRIC_P) -> np.ndarray:
    """
    D-FINE RandomPhotometricDistort 精確對齊實作
    brightness (0.875, 1.125), contrast (0.5, 1.5), saturation (0.5, 1.5), hue (-0.05, 0.05)
    每個操作獨立 p 機率
    """
    rng = np.random.RandomState(seed)
    pil = Image.fromarray(img_arr)
    # Brightness
    if rng.random() < p:
        factor = rng.uniform(BRIGHTNESS_RANGE[0], BRIGHTNESS_RANGE[1])
        pil = ImageEnhance.Brightness(pil).enhance(factor)
    # Contrast
    if rng.random() < p:
        factor = rng.uniform(CONTRAST_RANGE[0], CONTRAST_RANGE[1])
        pil = ImageEnhance.Contrast(pil).enhance(factor)
    # Saturation
    if rng.random() < p:
        factor = rng.uniform(SATURATION_RANGE[0], SATURATION_RANGE[1])
        pil = ImageEnhance.Color(pil).enhance(factor)
    # Hue
    if rng.random() < p:
        factor = rng.uniform(HUE_RANGE[0], HUE_RANGE[1])
        hsv = np.array(pil.convert('HSV')).astype(np.int16)
        # torchvision v2 hue shift: 0-255 range, factor * 255
        # PIL/HSV uses 0-179 for hue, factor * 179
        hsv[:, :, 0] = (hsv[:, :, 0] + int(factor * 179)) % 180
        hsv = np.clip(hsv, 0, 255).astype(np.uint8)
        pil = Image.fromarray(hsv, mode='HSV').convert('RGB')
    return np.array(pil)


def pre_resize(img: Image.Image, max_edge: int = MAX_EDGE) -> Image.Image:
    w, h = img.size
    if max(w, h) <= max_edge:
        return img
    scale = max_edge / max(w, h)
    return img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)


# Per-worker globals
_worker_cache = None
_worker_src_dir = None
_worker_img_id_to_file = None
_worker_img_id_to_anns = None


def _worker_init(src_dir_str, img_id_to_file, img_id_to_anns):
    global _worker_cache, _worker_src_dir, _worker_img_id_to_file, _worker_img_id_to_anns
    _worker_src_dir = Path(src_dir_str)
    _worker_img_id_to_file = img_id_to_file
    _worker_img_id_to_anns = img_id_to_anns
    _worker_cache = LRUCache(capacity=300)


def _load_image(img_id, max_edge=MAX_EDGE):
    if _worker_cache is None:
        return None
    cached = _worker_cache.get(img_id)
    if cached is not None:
        return cached
    file_name = _worker_img_id_to_file.get(img_id)
    if not file_name:
        return None
    path = _worker_src_dir / file_name
    if not path.exists():
        return None
    try:
        with Image.open(path) as im:
            im.load()
            arr = np.array(pre_resize(im, max_edge))
        _worker_cache.put(img_id, arr)
        return arr
    except Exception:
        return None


def process_one(task):
    img_id, boxes_anchor, ann_cats, out_dir_str, n_p = task
    out_dir = Path(out_dir_str)
    out_dir.mkdir(parents=True, exist_ok=True)
    local_imgs = []
    local_anns = []
    try:
        img_anchor = _load_image(img_id)
        if img_anchor is None:
            return img_id, local_imgs, local_anns, "load failed"
        h, w = img_anchor.shape[:2]
        # PIL 物件用於寫檔（cv2.imwrite 在 Windows 中文路徑 silent fail）
        from PIL import Image as PILImage
        def save_img(arr_rgb, path):
            pil = PILImage.fromarray(arr_rgb)
            pil.save(str(path), 'JPEG', quality=QUALITY, optimize=True)

        # 計算 scale factor (anchor 是 1024 max edge, 這裡是 960 max edge)
        # 從 boxes_anchor 推算原始解析度（boxes 在原始座標系）
        # boxes_anchor 是從原圖座標而來，需要縮放到 960
        # 假設 boxes_anchor 來自 images_resized/ (1024 max edge)
        # 縮放：scale = min(960/1024, ...) = 960/1024 (若原圖 > 1024)
        # 但 anchor img 已是 960，所以 scale_from_1024 = 960/1024
        scale_to_960 = 960.0 / 1024.0
        # 縮放 boxes
        boxes_960 = [[int(bx * scale_to_960), int(by * scale_to_960),
                      int(bw * scale_to_960), int(bh * scale_to_960)]
                     for bx, by, bw, bh in boxes_anchor]

        # ===== v0: base =====
        vid = make_variant_id(img_id, 0)
        fn = f"{img_id:06d}_v0.jpg"
        local_imgs.append({'id': vid, 'file_name': fn, 'width': w, 'height': h,
                          'variant': 'base', 'orig_id': img_id, 'aug_chain': 'none'})
        save_img(img_anchor, out_dir / fn)
        for ai, box in enumerate(boxes_960):
            local_anns.append({
                'id': vid * 1000 + ai,
                'image_id': vid,
                'category_id': ann_cats[ai],
                'bbox': list(box),
                'area': box[2] * box[3],
                'iscrowd': 0,
                'source': 'base',
                'aug_chain': 'none',
            })

        # ===== v1: hflip =====
        img_hflip = img_anchor[:, ::-1, :].copy()
        # hflip 必須在 960 座標系上做
        boxes_hflip = [[w - bx - bw, by, bw, bh] for bx, by, bw, bh in boxes_960]
        vid = make_variant_id(img_id, 1)
        fn = f"{img_id:06d}_v1.jpg"
        local_imgs.append({'id': vid, 'file_name': fn, 'width': w, 'height': h,
                          'variant': 'hflip', 'orig_id': img_id, 'aug_chain': 'hflip'})
        save_img(img_hflip, out_dir / fn)
        for ai, box in enumerate(boxes_hflip):
            local_anns.append({
                'id': vid * 1000 + ai,
                'image_id': vid,
                'category_id': ann_cats[ai],
                'bbox': list(box),
                'area': box[2] * box[3],
                'iscrowd': 0,
                'source': 'aug_hflip',
                'aug_chain': 'hflip',
            })

        # ===== v2..v(1+n_p): photometric =====
        for i in range(n_p):
            seed = (img_id * 100003 + i * 7 + 1) % (2**31)  # 確定性種子
            img_aug = photometric_augment_dfine(img_anchor, seed)
            vid = make_variant_id(img_id, 2 + i)
            fn = f"{img_id:06d}_v{2+i}.jpg"
            local_imgs.append({'id': vid, 'file_name': fn, 'width': w, 'height': h,
                              'variant': f'photo_{i}', 'orig_id': img_id,
                              'aug_chain': f'photometric_seed={seed}'})
            save_img(img_aug, out_dir / fn)
            for ai, box in enumerate(boxes_960):
                local_anns.append({
                    'id': vid * 1000 + ai,
                    'image_id': vid,
                    'category_id': ann_cats[ai],
                    'bbox': list(box),
                    'area': box[2] * box[3],
                    'iscrowd': 0,
                    'source': f'aug_photo_{i}',
                    'aug_chain': f'photometric_seed={seed}',
                })

        # ===== v(2+n_p): photometric + hflip =====
        seed = (img_id * 100003 + 99) % (2**31)
        img_aug = photometric_augment_dfine(img_anchor, seed)
        img_phflip = img_aug[:, ::-1, :].copy()
        # 先 photometric（無 box 變化），再 hflip
        boxes_phflip = [[w - bx - bw, by, bw, bh] for bx, by, bw, bh in boxes_960]
        vid = make_variant_id(img_id, 2 + n_p)
        fn = f"{img_id:06d}_v{2+n_p}.jpg"
        local_imgs.append({'id': vid, 'file_name': fn, 'width': w, 'height': h,
                          'variant': 'photo_hflip', 'orig_id': img_id,
                          'aug_chain': f'photometric+hflip_seed={seed}'})
        save_img(img_phflip, out_dir / fn)
        for ai, box in enumerate(boxes_phflip):
            local_anns.append({
                'id': vid * 1000 + ai,
                'image_id': vid,
                'category_id': ann_cats[ai],
                'bbox': list(box),
                'area': box[2] * box[3],
                'iscrowd': 0,
                'source': 'aug_photo_hflip',
                'aug_chain': f'photometric+hflip_seed={seed}',
            })

        return img_id, local_imgs, local_anns, None
    except Exception as e:
        return img_id, local_imgs, local_anns, str(e)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--n-photometric', type=int, default=N_PHOTOMETRIC)
    parser.add_argument('--max-edge', type=int, default=MAX_EDGE)
    parser.add_argument('--quality', type=int, default=QUALITY)
    parser.add_argument('--limit', type=int, default=0, help='僅處理前 N 張（測試用）')
    args = parser.parse_args()

    random.seed(SEED)
    np.random.seed(SEED)

    print("=" * 60)
    print(f"D-FINE 完整 augmentation 預計算 v4 (最高品質)")
    print(f"  brightness={BRIGHTNESS_RANGE}, contrast={CONTRAST_RANGE}")
    print(f"  saturation={SATURATION_RANGE}, hue={HUE_RANGE}, p={PHOTOMETRIC_P}")
    print(f"  photometric 變體={args.n_photometric}, max_edge={args.max_edge}, q{args.quality}")
    print(f"  總變體/張: 1 base + 1 hflip + {args.n_photometric} photo + 1 photo+hflip = {2 + args.n_photometric + 1}")
    print(f"  workers={args.workers}")
    print("=" * 60)

    print(f"\n[1] 載入 train anns...")
    with open(TRAIN_JSON, encoding='utf-8') as f:
        d = json.load(f)
    img_id_to_file = {im['id']: im['file_name'] for im in d['images']}
    img_id_to_anns = defaultdict(list)
    for ann in d['annotations']:
        img_id_to_anns[ann['image_id']].append(ann)
    print(f"    影像: {len(img_id_to_file)}, anns: {len(d['annotations'])}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"\n[2] 構建 tasks...")
    tasks = []
    for img_id in sorted(img_id_to_file.keys()):
        if args.limit and len(tasks) >= args.limit:
            break
        anns = img_id_to_anns.get(img_id, [])
        if not anns:
            continue
        boxes_anchor = [[a['bbox'][0], a['bbox'][1], a['bbox'][2], a['bbox'][3]] for a in anns]
        ann_cats = [a['category_id'] for a in anns]
        tasks.append((img_id, boxes_anchor, ann_cats, str(OUT_DIR), args.n_photometric))
    print(f"    tasks: {len(tasks)}")

    print(f"\n[3] 開始生成變體 (workers={args.workers}, lazy load)...")
    t0 = time.time()
    new_images = []
    new_annotations = []
    n_ok = n_err = 0
    err_msgs = []
    last_print = 0

    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_worker_init,
        initargs=(str(SRC_DIR), img_id_to_file, dict(img_id_to_anns))
    ) as ex:
        for i, (img_id, imgs, anns, err) in enumerate(ex.map(process_one, tasks, chunksize=8)):
            if err is not None:
                n_err += 1
                if len(err_msgs) < 10:
                    err_msgs.append((img_id, err))
            else:
                n_ok += 1
                new_images.extend(imgs)
                new_annotations.extend(anns)
            if (i + 1) - last_print >= 500 or (i + 1) == len(tasks):
                elapsed = time.time() - t0
                rate = (i + 1) / max(elapsed, 0.1)
                eta = (len(tasks) - i - 1) / max(rate, 0.001)
                print(f"  [{i+1}/{len(tasks)}] {rate:.1f} img/s, "
                      f"ETA {eta/60:.1f} min, ok={n_ok} err={n_err}, "
                      f"new_imgs={len(new_images)}")
                last_print = i + 1

    elapsed = time.time() - t0
    print(f"\n  完成：")
    print(f"    ok: {n_ok}, err: {n_err}")
    print(f"    耗時: {elapsed/60:.1f} min")
    if err_msgs:
        print(f"    前 5 errors:")
        for img_id, msg in err_msgs[:5]:
            print(f"      img {img_id}: {str(msg)[:100]}")

    if args.limit:
        print(f"\n[--limit 模式] 不寫入 JSON")
        return

    print(f"\n[4] 寫入擴充 JSON {OUT_TRAIN_JSON}...")
    new_d = {
        'images': d['images'] + new_images,
        'annotations': d['annotations'] + new_annotations,
        'categories': d['categories'],
        'info': d.get('info', {'description': 'MDImageNet + D-FINE pre-augmented cache (Q95, max_edge=960)'}),
    }
    with open(OUT_TRAIN_JSON, 'w', encoding='utf-8') as f:
        json.dump(new_d, f, ensure_ascii=False, indent=1)
    print(f"    [OK] 寫入完成")
    print(f"    原: {len(d['images'])} 影像, {len(d['annotations'])} anns")
    print(f"    擴充: {len(new_d['images'])} 影像, {len(new_d['annotations'])} anns")
    print(f"    輸出目錄: {OUT_DIR}")
    print(f"    預估大小: {len(new_images) * 250 / 1024:.1f} GB (假設 250KB/影像 @ Q95)")

if __name__ == "__main__":
    main()
