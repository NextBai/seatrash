"""
Phase 0 Step 8e: cut external objects to Dense CP bank
- 從 4 源（其實只外部 3 源）依 class_mapping.json 切單一物件
- 輸出 data/external_dense_cp_bank/
  - objects/{target_class_id:03d}/{source}_{idx:06d}.png  (裁切後物件)
  - manifest.json  (COCO-style ann 引用)
  - bank_stats.json
- 確定性：seed=42
- 限制：每 target class 至多 N 個物件（避免 bank 過大）
"""
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
import os

import cv2
import numpy as np
from PIL import Image as PILImage

# 路徑一律倉庫相對，並留環境變數覆寫點（說明見 docs/reproduction.md）
REPO_ROOT = Path(__file__).resolve().parents[2]

SEED = 42
DATA_ROOT = Path(os.environ.get("SEATRASH_DATA", str(REPO_ROOT / "data")))
RESEARCH_DATA = Path(os.environ.get(
    "SEATRASH_RESEARCH_DATA", str(REPO_ROOT / "research" / "data")))
PROJECT_ROOT = REPO_ROOT  # 倉庫根別名（不隨 SEATRASH_DATA 漂移）
CONFIG_PATH = REPO_ROOT / "configs/class_mapping.json"
BANK_DIR = RESEARCH_DATA / "external_dense_cp_bank"
OBJ_DIR = BANK_DIR / "objects"
MANIFEST_PATH = BANK_DIR / "manifest.json"
STATS_PATH = BANK_DIR / "bank_stats.json"

MAX_PER_TARGET = 200  # 避免 bank 過大
MIN_BOX_AREA = 32 * 32  # 太小的 box 跳過
MIN_BOX_SIDE = 16  # 任一邊 < 16 跳過

def imread_as_bgr(p: Path):
    try:
        pil = PILImage.open(p).convert('RGB')
        return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
    except Exception:
        return None

def load_class_mapping() -> dict:
    with open(CONFIG_PATH, encoding='utf-8') as f:
        return json.load(f)

# ---------- Source loaders（與 build_contact_sheet 相同） ----------
def iter_roboflow_anns():
    base = RESEARCH_DATA / "marine-debris-yolo.v1i.coco"
    cat_name_to_id = {}  # Roboflow: "plastic_bottle" → 1
    for split in ['train', 'valid']:
        p = base / split / "_annotations.coco.json"
        with open(p, encoding='utf-8') as f:
            data = json.load(f)
        for c in data['categories']:
            cat_name_to_id[c['name']] = c['id']
        img_dir = base / split
        id_to_file = {im['id']: im['file_name'] for im in data['images']}
        for a in data['annotations']:
            yield {
                'source': 'Roboflow',
                'category_id_roboflow': a['category_id'],
                'category_name': next((c['name'] for c in data['categories'] if c['id']==a['category_id']), None),
                'bbox': a['bbox'],
                'image_id': a['image_id'],
                'file_name': id_to_file.get(a['image_id']),
                'image_path': img_dir / id_to_file.get(a['image_id'], ''),
            }
        cat_name_to_id.clear()  # reset for next split (slight overhead, ok)

def iter_seaclear_anns():
    base = RESEARCH_DATA / "SeaClear/Seaclear Marine Debris Dataset"
    with open(base / "dataset.json", encoding='utf-8') as f:
        data = json.load(f)
    fname_to_path = {p.name: p for p in base.rglob('*.jpg')}
    cat_id_to_name = {c['id']: c['name'] for c in data['categories']}
    id_to_file = {im['id']: im['file_name'] for im in data['images']}
    for a in data['annotations']:
        yield {
            'source': 'SeaClear',
            'category_id_seaclear': a['category_id'],
            'category_name': cat_id_to_name.get(a['category_id']),
            'bbox': a['bbox'],
            'image_id': a['image_id'],
            'file_name': id_to_file.get(a['image_id']),
            'image_path': fname_to_path.get(id_to_file.get(a['image_id'])),
        }

def iter_taco_anns():
    import csv
    base = RESEARCH_DATA / "TACO/data"
    csv_path = RESEARCH_DATA / "TACO/meta_df.csv"
    fname_to_path = {p.name: p for p in base.rglob('*.jpg')}
    # TACO 用 cat_name 而非 cat_id 對映（mapping.json 用 cat_name）
    with open(csv_path, encoding='utf-8') as f:
        r = csv.DictReader(f)
        for row in r:
            yield {
                'source': 'TACO',
                'category_name': row['cat_name'],
                'category_id_taco': int(row['cat_id']),
                'bbox': [float(row['x']), float(row['y']), float(row['width']), float(row['height'])],
                'file_name': row['img_file'],
                'image_path': fname_to_path.get(Path(row['img_file']).name),
            }

# ---------- Mapping resolver ----------
def resolve_target(cat_name: str, source: str, mapping_data: dict,
                   source_cat_id=None) -> int | None:
    src = mapping_data['mappings'].get(source, {})
    norm = cat_name.replace(' ', '_')
    candidates = [norm, cat_name]
    if source_cat_id is not None:
        candidates.insert(0, f"{source_cat_id}_{norm}")
        candidates.insert(1, f"{source_cat_id}_{cat_name}")
    for k in candidates:
        entry = src.get(k)
        if entry is None:
            continue
        target = entry.get('target')
        if target == 'DROP' or target == '_risky':
            return None
        if isinstance(target, int) and 0 <= target <= 33:
            return target
    return None

# ---------- Main ----------
def main():
    rng = random.Random(SEED)
    print("=" * 60)
    print("Phase 0 Step 8e: Cut external objects → Dense CP bank")
    print("=" * 60)

    OBJ_DIR.mkdir(parents=True, exist_ok=True)
    mapping_data = load_class_mapping()
    print(f"[OK] class_mapping loaded ({len(mapping_data['mappings'])} sources)")

    manifest = []  # COCO-like list of ann
    skipped = Counter()
    used_per_target = Counter()
    next_ann_id = 1

    # 累積每個 target 的 ann list
    by_target = defaultdict(list)

    # --- Roboflow ---
    print("\n[1] Roboflow 切物件...")
    rf_count = 0
    for ann in iter_roboflow_anns():
        tgt = resolve_target(ann['category_name'], 'Roboflow', mapping_data,
                             source_cat_id=ann['category_id_roboflow'])
        if tgt is None:
            skipped['Roboflow_drop'] += 1
            continue
        by_target[tgt].append({**ann, 'target_class_id': tgt})
        rf_count += 1
    print(f"    {rf_count} anns with valid mapping")

    # --- SeaClear ---
    print("\n[2] SeaClear 切物件...")
    sc_count = 0
    for ann in iter_seaclear_anns():
        tgt = resolve_target(ann['category_name'], 'SeaClear', mapping_data,
                             source_cat_id=ann['category_id_seaclear'])
        if tgt is None:
            skipped['SeaClear_drop'] += 1
            continue
        by_target[tgt].append({**ann, 'target_class_id': tgt})
        sc_count += 1
    print(f"    {sc_count} anns with valid mapping")

    # --- TACO ---
    print("\n[3] TACO 切物件...")
    tc_count = 0
    for ann in iter_taco_anns():
        tgt = resolve_target(ann['category_name'], 'TACO', mapping_data,
                             source_cat_id=ann['category_id_taco'])
        if tgt is None:
            skipped['TACO_drop'] += 1
            continue
        by_target[tgt].append({**ann, 'target_class_id': tgt})
        tc_count += 1
    print(f"    {tc_count} anns with valid mapping")

    print(f"\n[summary] by target counts: {dict((k, len(v)) for k, v in sorted(by_target.items()))}")
    print(f"[summary] skipped: {dict(skipped)}")

    # --- 切實際物件（每 target 至多 MAX_PER_TARGET）---
    print("\n[4] 切實際物件 PNG（每 target 至多 {} 個）...".format(MAX_PER_TARGET))
    cut_count = 0
    cut_by_target = Counter()
    cut_by_source = Counter()
    for tgt, anns in sorted(by_target.items()):
        rng.shuffle(anns)
        selected = anns[:MAX_PER_TARGET]
        out_dir = OBJ_DIR / f"{tgt:03d}"
        out_dir.mkdir(parents=True, exist_ok=True)
        for idx, ann in enumerate(selected):
            img = imread_as_bgr(ann['image_path'])
            if img is None:
                skipped['image_load_fail'] += 1
                continue
            x, y, w, h = ann['bbox']
            x, y, w, h = int(x), int(y), int(w), int(h)
            if w < MIN_BOX_SIDE or h < MIN_BOX_SIDE or w * h < MIN_BOX_AREA:
                skipped['box_too_small'] += 1
                continue
            x2 = min(img.shape[1], x + w)
            y2 = min(img.shape[0], y + h)
            x = max(0, x); y = max(0, y)
            if x2 <= x or y2 <= y:
                skipped['invalid_box'] += 1
                continue
            crop = img[y:y2, x:x2]
            if crop.size == 0:
                skipped['empty_crop'] += 1
                continue
            # 存為 PNG（PIL 規避 cv2 中文路徑 bug）
            # TACO ann 沒有 image_id；用 file_name + idx 區分
            ann_id = ann.get('image_id', ann.get('file_name', 'unk'))
            ann_id_safe = str(ann_id).replace('/', '_').replace('\\', '_')
            obj_filename = f"{ann['source']}_{ann_id_safe}_{idx:06d}.png"
            obj_path = out_dir / obj_filename
            pil = PILImage.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
            pil.save(str(obj_path))
            manifest.append({
                'id': next_ann_id, 'image_id': cut_count,
                'category_id': tgt,
                'source': ann['source'],
                'original_category': ann.get('category_name'),
                'bbox': [x, y, x2 - x, y2 - y],
                'orig_bbox': [x, y, w, h],
                'object_path': f"objects/{tgt:03d}/{obj_filename}",
                'orig_image_path': str(ann['image_path']),
            })
            next_ann_id += 1
            cut_count += 1
            cut_by_target[tgt] += 1
            cut_by_source[ann['source']] += 1

    print(f"\n[OK] cut {cut_count} objects to {OBJ_DIR}")
    print(f"     by target: {dict(sorted(cut_by_target.items()))}")
    print(f"     by source: {dict(cut_by_source)}")
    print(f"     skipped:  {dict(skipped)}")

    # --- 寫 manifest 與 stats ---
    with open(MANIFEST_PATH, 'w', encoding='utf-8') as f:
        json.dump({'annotations': manifest, 'n_total': len(manifest)}, f, ensure_ascii=False, indent=2)
    stats = {
        'phase': 'Phase 0 Step 8e',
        'date': '2026-08-21',
        'seed': SEED,
        'max_per_target': MAX_PER_TARGET,
        'cut_count': cut_count,
        'cut_by_target': dict(cut_by_target),
        'cut_by_source': dict(cut_by_source),
        'skipped': dict(skipped),
        'note': 'R6 自動切換後，SeaClear 僅 7 個非 drop 映射；TACO 提供大多數物件',
    }
    with open(STATS_PATH, 'w', encoding='utf-8') as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print(f"\n[OK] {MANIFEST_PATH}")
    print(f"[OK] {STATS_PATH}")

    print("\n" + "=" * 60)
    print("Step 8e COMPLETE")
    print("=" * 60)

if __name__ == "__main__":
    main()
