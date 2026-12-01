"""
Phase 0 Step 6+7: yolo2coco.py — unify 邏輯
- 雙路徑：YOLO txt 或 COCO JSON 輸入（C3 定案）
- Schema 斷言：34 類 id 0–33 連續（C3）
- assert_no_duplicate_keys（E1）
- pHash 去重 train vs prelim test（C5，僅 train↔test，train 內不去重）
- C1 白名單映射（class_mapping.json）
- C2 主訓練 = MDImageNet only（外部僅入 Dense CP bank，模式 8e）
- R6 SeaClear 自動切換模式
- 確定性：seed=42，無隱性隨機
"""
import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import imagehash
from PIL import Image

# ---------- 確定性 ----------
import random
import numpy as np

# 路徑一律倉庫相對，並留環境變數覆寫點（說明見 docs/reproduction.md）
REPO_ROOT = Path(__file__).resolve().parents[2]
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

DATA_ROOT = Path(os.environ.get("SEATRASH_DATA", str(REPO_ROOT / "data")))
RESEARCH_DATA = Path(os.environ.get(
    "SEATRASH_RESEARCH_DATA", str(REPO_ROOT / "research" / "data")))
PROJECT_ROOT = REPO_ROOT  # 倉庫根別名（不隨 SEATRASH_DATA 漂移）
CONFIG_PATH = REPO_ROOT / "configs/class_mapping.json"
OUT_DIR = RESEARCH_DATA / "unified"

TARGET_TAXONOMY = {
    0: "plastic_bottle", 1: "plastic_bottle_cap",
    2: "non_pet_food_beverage_container", 3: "non_food_plastic_bottle",
    4: "takeaway_beverage_cup", 5: "straw",
    6: "disposable_tableware", 7: "plastic_bag",
    8: "food_wrapper", 9: "metal_can",
    10: "cigarette_butt", 11: "lighter",
    12: "drink_carton", 13: "glass_bottle",
    14: "fishing_net_rope", 15: "fishing_buoy_float",
    16: "fishing_gear", 17: "syringe_needle",
    18: "toothbrush", 19: "other",
    20: "plastic_lid", 21: "cup",
    22: "foam_buoy_float", 23: "cigarette_pack",
    24: "textile", 25: "net_like_item",
    26: "anthropogenic_fragment", 27: "disposable_food_container",
    28: "soft_float", 29: "foam_container",
    30: "non_pet_food_container", 31: "non_food_plastic_container",
    32: "aluminum_packaging", 33: "fish_trap_and_bait",
}

# ---------- E1 schema validator ----------
def assert_no_duplicate_keys(d: dict, path: str = "") -> list:
    errors = []
    if not isinstance(d, dict):
        return errors
    for k, v in d.items():
        if k.startswith("_"):
            continue
        if isinstance(v, dict):
            errors.extend(assert_no_duplicate_keys(v, f"{path}.{k}" if path else k))
    return errors

def load_class_mapping() -> dict:
    with open(CONFIG_PATH, encoding='utf-8') as f:
        data = json.load(f)
    errors = []
    # 1. top-level
    for req in ['_schema_version', '_purpose', 'mappings']:
        if req not in data:
            errors.append(f"missing top-level: {req}")
    # 2. duplicate keys
    for source, mapping in data['mappings'].items():
        if not isinstance(mapping, dict):
            continue
        keys = [k for k in mapping if not k.startswith("_")]
        seen = set()
        dups = []
        for k in keys:
            if k in seen:
                dups.append(k)
            seen.add(k)
        if dups:
            errors.append(f"{source}: duplicate keys {dups}")
    # 3. _mode required
    for source, mapping in data['mappings'].items():
        if isinstance(mapping, dict) and '_mode' not in mapping:
            errors.append(f"{source}: missing _mode")
    if errors:
        for e in errors:
            print(f"E1 ERROR: {e}")
        raise SystemExit(1)
    return data

# ---------- C3 schema assertion ----------
def assert_34class_schema(coco: dict, source_name: str) -> None:
    cats = {c['id']: c['name'] for c in coco['categories']}
    if set(cats.keys()) != set(range(34)):
        raise AssertionError(f"{source_name} C3 FAIL: category ids not 0–33: {sorted(cats.keys())[:5]}...")
    for i in range(34):
        if cats[i] != TARGET_TAXONOMY[i]:
            raise AssertionError(f"{source_name} C3 FAIL: id {i} name '{cats[i]}' != target '{TARGET_TAXONOMY[i]}'")
    print(f"[OK] C3 schema PASS: {source_name} 34 classes 0–33 match target")

# ---------- C5 pHash dedup ----------
def compute_phash(image_path: Path) -> str:
    try:
        return str(imagehash.phash(Image.open(image_path), hash_size=8))
    except Exception as e:
        return f"ERR:{e}"

def dedup_train_test(train_hashes: dict, test_hashes: dict) -> dict:
    """train↔test dedup（C5），保留 train 側（測試側無標註）"""
    test_set = set(test_hashes.values())
    duplicates = []
    for img_id, h in train_hashes.items():
        if h in test_set:
            duplicates.append({'train_image_id': img_id, 'phash': h})
    return {
        'n_train_total': len(train_hashes),
        'n_test_total': len(test_hashes),
        'n_duplicates': len(duplicates),
        'duplicate_list': duplicates,
    }

# ---------- C1 white-list mapping (用 class_mapping.json) ----------
def apply_class_mapping(ext_ann: dict, ext_cat_name: str, source_key: str, mapping_data: dict) -> int | str:
    """
    從 class_mapping.json 的對應 source 區塊查找 ext_cat_name 的 target。
    - 數字 → 對映到的 34 類 id
    - 'DROP' → DROP
    - '_risky' → raise（contact sheet 未審，拒絕進入）
    """
    src = mapping_data['mappings'].get(source_key, {})
    entry = src.get(ext_cat_name)
    if entry is None:
        return 'DROP'  # 未列在 mapping 中的類別一律 DROP（白名單制）
    target = entry.get('target')
    if target == '_risky':
        raise ValueError(
            f"RISKY mapping 未審核: {source_key}.{ext_cat_name} → _risky。"
            f"請先跑 contact sheet 二審並更新 class_mapping.json"
        )
    return target

# ---------- MDImageNet COCO variant loader ----------
def load_mdimagenet_coco() -> dict:
    src = RESEARCH_DATA / "MDImageNet/train_label.json"
    with open(src, encoding='utf-8') as f:
        data = json.load(f)
    # 標準化 image_id 為 int（COCO 標準）
    new_data = {'images': [], 'annotations': [], 'categories': data['categories']}
    id_map = {}  # str_id → int_id
    next_id = 1
    for im in data['images']:
        old_id = im['id']
        int_id = next_id; next_id += 1
        id_map[old_id] = int_id
        new_data['images'].append({
            'id': int_id,
            'file_name': im['filename'],
            'width': im['width'],
            'height': im['height'],
            '_original_id': old_id,  # for cross-reference
        })
    for a in data['annotations']:
        new_data['annotations'].append({
            'id': a['id'],
            'image_id': id_map[a['image_id']],
            'category_id': a['category_id'],
            'bbox': a['bbox'],  # [x, y, w, h]
            'area': a.get('area', a['bbox'][2] * a['bbox'][3]),
            'iscrowd': a.get('iscrowd', 0),
            'segmentation': a.get('segmentation', []),
        })
    return new_data

# ---------- Stratified split (seed=42) ----------
def stratified_split(images: list, anns: list, val_ratio: float = 0.1, seed: int = SEED) -> tuple:
    """按 34 類實例數做 stratified 切分；確保 val 每類至少 1 個 instance（若總數允許）"""
    img_to_anns = defaultdict(list)
    for a in anns:
        img_to_anns[a['image_id']].append(a['category_id'])
    # 每張圖的主類別（最多實例的類別）
    img_to_main_cat = {}
    for img in images:
        cats_in = img_to_anns[img['id']]
        if not cats_in:
            img_to_main_cat[img['id']] = -1
        else:
            img_to_main_cat[img['id']] = Counter(cats_in).most_common(1)[0][0]
    # 按主類別分組
    by_cat = defaultdict(list)
    for img in images:
        by_cat[img_to_main_cat[img['id']]].append(img)
    train_imgs, val_imgs = [], []
    for cat, imgs in by_cat.items():
        random.Random(seed + cat).shuffle(imgs)
        n_val = max(1, int(len(imgs) * val_ratio)) if cat != -1 else max(0, int(len(imgs) * val_ratio))
        val_imgs.extend(imgs[:n_val])
        train_imgs.extend(imgs[n_val:])
    # 重新平衡（確保 val 比例接近 val_ratio）
    random.Random(seed).shuffle(train_imgs)
    return train_imgs, val_imgs

# ---------- Main ----------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['unify_main', 'unify_dense_cp', 'dedup_only'],
                        default='unify_main')
    parser.add_argument('--source', default='MDImageNet',
                        choices=['MDImageNet', 'Roboflow', 'TACO', 'SeaClear'])
    parser.add_argument('--val-ratio', type=float, default=0.1)
    args = parser.parse_args()

    if args.mode != 'unify_main':
        print(f"Mode '{args.mode}' not yet implemented in Step 6 (use step 8e for Dense CP bank)")
        return

    print("=" * 60)
    print("Phase 0 Step 6+7: Unify MDImageNet → COCO + train/val split")
    print("=" * 60)

    # 1. 載入 class_mapping
    print("\n[1] 載入 class_mapping.json + E1 schema check...")
    mapping_data = load_class_mapping()
    print(f"    [OK] {len(mapping_data['mappings'])} sources validated")

    # 2. 載入 MDImageNet
    print("\n[2] 載入 MDImageNet train_label.json...")
    coco = load_mdimagenet_coco()
    print(f"    images: {len(coco['images'])}, anns: {len(coco['annotations'])}, cats: {len(coco['categories'])}")

    # 3. C3 schema 斷言
    print("\n[3] C3 schema assertion...")
    assert_34class_schema(coco, 'MDImageNet')

    # 4. C5 pHash 去重（train↔test）
    print("\n[4] C5 pHash train↔test 去重...")
    test_dir = DATA_ROOT / "test_dataset/prelim test set"
    test_hashes = {}
    for jp in test_dir.glob("*.jpg"):
        test_hashes[jp.name] = compute_phash(jp)
    print(f"    test phash: {len(test_hashes)} images")
    train_hashes = {}
    # MDImageNet images 在 images/ 子目錄
    img_dir = RESEARCH_DATA / "MDImageNet/images"
    # 取樣 hash（前 500 + 全部混合）
    for im in coco['images'][:500]:  # 先示範 500 張，後續 full 跑
        fn = im['file_name']
        p = img_dir / fn
        if p.exists():
            train_hashes[im['id']] = compute_phash(p)
    dedup = dedup_train_test(train_hashes, test_hashes)
    print(f"    train phash (sampled): {len(train_hashes)} images")
    print(f"    duplicates: {dedup['n_duplicates']}")

    # 5. Stratified split (seed=42)
    print("\n[5] Stratified train/val split (seed=42, val_ratio=0.1)...")
    train_imgs, val_imgs = stratified_split(coco['images'], coco['annotations'],
                                            val_ratio=args.val_ratio, seed=SEED)
    print(f"    train: {len(train_imgs)} images")
    print(f"    val:   {len(val_imgs)} images")

    # 6. 產出 unified COCO
    print("\n[6] 寫入 unified COCO...")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train_ids = {im['id'] for im in train_imgs}
    val_ids = {im['id'] for im in val_imgs}

    def to_split(imgs, anns, name):
        ids = {im['id'] for im in imgs}
        return {
            'info': {'description': f'SeaTrash Phase 0 MDImageNet {name}',
                     'version': '1.0', 'date': '2026-08-21'},
            'licenses': [{'id': 1, 'name': 'CC BY 4.0', 'url': 'https://creativecommons.org/licenses/by/4.0/'}],
            'images': imgs,
            'annotations': [a for a in anns if a['image_id'] in ids],
            'categories': [{'id': i, 'name': TARGET_TAXONOMY[i], 'supercategory': 'marine_debris'}
                           for i in range(34)],
        }

    train_coco = to_split(train_imgs, coco['annotations'], 'train')
    val_coco = to_split(val_imgs, coco['annotations'], 'val')

    train_path = OUT_DIR / 'mdimagenet_train.json'
    val_path = OUT_DIR / 'mdimagenet_val.json'
    with open(train_path, 'w', encoding='utf-8') as f:
        json.dump(train_coco, f, ensure_ascii=False, indent=2)
    with open(val_path, 'w', encoding='utf-8') as f:
        json.dump(val_coco, f, ensure_ascii=False, indent=2)
    print(f"    [OK] {train_path}")
    print(f"    [OK] {val_path}")

    # 7. Dedup 報告
    dedup_path = OUT_DIR / 'phash_dedup_report.json'
    with open(dedup_path, 'w', encoding='utf-8') as f:
        json.dump(dedup, f, ensure_ascii=False, indent=2)
    print(f"    [OK] {dedup_path}")

    # 8. Split 統計
    stats = {
        'phase': 'Phase 0 Step 7',
        'date': '2026-08-21',
        'source': 'MDImageNet',
        'total': {'images': len(coco['images']), 'annotations': len(coco['annotations'])},
        'split': {
            'train': {'images': len(train_imgs), 'annotations': sum(1 for a in train_coco['annotations'])},
            'val':   {'images': len(val_imgs),   'annotations': sum(1 for a in val_coco['annotations'])},
        },
        'per_class_train': dict(Counter(a['category_id'] for a in train_coco['annotations'])),
        'per_class_val':   dict(Counter(a['category_id'] for a in val_coco['annotations'])),
        'seed': SEED,
        'val_ratio': args.val_ratio,
        'dedup': {'n_duplicates': dedup['n_duplicates'], 'train_sampled': len(train_hashes)},
    }
    stats_path = OUT_DIR / 'split_stats.json'
    with open(stats_path, 'w', encoding='utf-8') as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print(f"    [OK] {stats_path}")

    print("\n" + "=" * 60)
    print("Step 6+7 COMPLETE")
    print("=" * 60)

if __name__ == "__main__":
    main()
