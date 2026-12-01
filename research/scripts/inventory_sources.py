"""
Phase 0 Step 4: 4-source inventory
- 僅產出結構化摘要（不讀全影像）
- 統計：每源總圖、總 ann、每類實例數、解析度分佈、bbox 面積
- 不過濾、不丟棄、不寫 GT（步驟 5–8 處理）
- 確定性、純讀、無隱性隨機
"""
import json
from pathlib import Path
import os
from collections import Counter, defaultdict

# 路徑一律倉庫相對，並留環境變數覆寫點（說明見 docs/reproduction.md）
REPO_ROOT = Path(__file__).resolve().parents[2]

DATA_ROOT = Path(os.environ.get("SEATRASH_DATA", str(REPO_ROOT / "data")))
RESEARCH_DATA = Path(os.environ.get(
    "SEATRASH_RESEARCH_DATA", str(REPO_ROOT / "research" / "data")))

# 34 類清單（MDImageNet 本地英文，id 0–33）
TARGET_CATEGORIES = {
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

# ============ Source 1: MDImageNet (主訓練集) ============
def inventory_mdimagenet():
    json_path = RESEARCH_DATA / "MDImageNet/train_label.json"
    with open(json_path) as f:
        data = json.load(f)
    images = data['images']
    anns = data['annotations']
    cats = {c['id']: c['name'] for c in data['categories']}
    # 驗證 34 類 id 連續 + 與 TARGET 一致
    cat_ids = sorted(cats.keys())
    cat_id_set = set(cat_ids)
    target_set = set(TARGET_CATEGORIES.keys())
    schema_ok = (cat_id_set == target_set and
                 all(TARGET_CATEGORIES[i] == cats[i] for i in range(34)))
    return {
        'source': 'MDImageNet',
        'role': 'main_train',
        'n_images': len(images),
        'n_annotations': len(anns),
        'n_categories': len(cats),
        'category_ids': cat_ids,
        'category_names_sample': {i: cats[i] for i in range(5)},
        'category_id_0_33_continuous': cat_ids == list(range(34)),
        'category_name_match_target': all(TARGET_CATEGORIES[i] == cats[i] for i in range(34)),
        'C3_schema_pass': schema_ok,
        'width_dist_sample': [im['width'] for im in images[:50]],
        'height_dist_sample': [im['height'] for im in images[:50]],
        'unique_widths': len(set(im['width'] for im in images)),
        'unique_heights': len(set(im['height'] for im in images)),
        'cat_to_n_ann': dict(Counter(a['category_id'] for a in anns)),
        'note': 'image_id 為字串 (非 int COCO 標準)；本地副本即權威訓練集（定案）',
    }

# ============ Source 2: marine-debris-yolo.v1i.coco (Roboflow) ============
def inventory_roboflow():
    out = {'source': 'Roboflow_marine_debris_yolo',
           'role': 'external_dense_cp_bank_only',
           'splits': {}}
    for split in ['train', 'valid', 'test']:
        json_path = RESEARCH_DATA / f"marine-debris-yolo.v1i.coco/{split}/_annotations.coco.json"
        with open(json_path) as f:
            data = json.load(f)
        cats = {c['id']: c['name'] for c in data['categories']}
        out['splits'][split] = {
            'n_images': len(data['images']),
            'n_annotations': len(data['annotations']),
            'n_categories': len(cats),
            'category_ids': sorted(cats.keys()),
            'category_names': cats,
        }
    return out

# ============ Source 3: TACO ============
def inventory_taco():
    import csv
    csv_path = RESEARCH_DATA / "TACO/meta_df.csv"
    rows = []
    with open(csv_path) as f:
        r = csv.DictReader(f)
        for row in r:
            rows.append(row)
    n_images = len(set(r['img_id'] for r in rows))
    n_ann = len(rows)
    cats = set((r['cat_id'], r['cat_name'], r['supercategory']) for r in rows)
    cat_to_n = {}
    for r in rows:
        cid = int(r['cat_id'])
        cat_to_n[cid] = cat_to_n.get(cid, 0) + 1
    return {
        'source': 'TACO',
        'role': 'external_dense_cp_bank_only',
        'n_images_unique': n_images,
        'n_annotations': n_ann,
        'n_categories': len(cats),
        'category_id_range': [min(int(c[0]) for c in cats), max(int(c[0]) for c in cats)],
        'n_image_dirs': 15,
        'cat_to_n_ann': cat_to_n,
        'note': 'cat_id 範圍 0–60，supercategory 為分組關鍵；CSV 提供 bbox (x,y,w,h) 與 area',
    }

# ============ Source 4: SeaClear ============
def inventory_seaclear():
    json_path = RESEARCH_DATA / "SeaClear/Seaclear Marine Debris Dataset/dataset.json"
    with open(json_path) as f:
        data = json.load(f)
    images = data['images']
    anns = data['annotations']
    cats = {c['id']: c['name'] for c in data['categories']}
    # 計算每地點影像數
    by_loc = Counter()
    for im in images:
        for k in ['location', 'site', 'region']:
            if k in im:
                by_loc[im[k]] += 1
                break
    # 非海廢類（擬 DROP）
    non_debris_kw = ['animal_', 'rov_', 'brick_', 'branch_', 'furniture_',
                     'plant', 'wreckage_', 'unknown_instance']
    n_non_debris_ann = sum(1 for a in anns
                           if any(kw in cats.get(a['category_id'], '')
                                  for kw in non_debris_kw))
    n_non_debris_cat = sum(1 for cid, cname in cats.items()
                           if any(kw in cname for kw in non_debris_kw))
    return {
        'source': 'SeaClear',
        'role': 'external_dense_cp_bank_only',
        'n_images': len(images),
        'n_annotations': len(anns),
        'n_categories': len(cats),
        'category_id_range': [min(cats.keys()), max(cats.keys())],
        'n_non_debris_categories': n_non_debris_cat,
        'n_non_debris_annotations': n_non_debris_ann,
        'n_non_debris_ratio': round(n_non_debris_ann / max(1, len(anns)), 4),
        'image_resize_note': '1920x1080 (per README)',
        'cat_to_n_ann': dict(Counter(a['category_id'] for a in anns)),
    }

# ============ Test set inventory ============
def inventory_test():
    test_dir = DATA_ROOT / "test_dataset/prelim test set"
    jpgs = list(test_dir.glob("*.jpg"))
    return {
        'source': 'prelim_test',
        'role': 'final_inference_only',
        'n_images': len(jpgs),
        'note': '零標註；純 inference；禁人工檢視（C5）',
    }

# ============ Main ============
if __name__ == "__main__":
    out = {
        'phase': 'Phase 0 Step 4',
        'date': '2026-08-21',
        'main_train_source': 'MDImageNet_local（本地權威訓練集）',
        'inventory': {
            'MDImageNet': inventory_mdimagenet(),
            'Roboflow': inventory_roboflow(),
            'TACO': inventory_taco(),
            'SeaClear': inventory_seaclear(),
            'prelim_test': inventory_test(),
        },
    }
    # 寫入 PHASE0 暫存
    out_path = REPO_ROOT / "research/docs/phase0_step4_inventory.json"
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"Written: {out_path}")
    # 控制台摘要
    print("\n========== INVENTORY SUMMARY ==========")
    for name, d in out['inventory'].items():
        if name == 'prelim_test':
            print(f"\n[{name}] {d['n_images']} images (no ann)")
        elif name == 'Roboflow':
            for split, sd in d['splits'].items():
                print(f"\n[{name}.{split}] imgs={sd['n_images']} anns={sd['n_annotations']} cats={sd['n_categories']}")
        else:
            extras = ''
            if 'C3_schema_pass' in d:
                extras = f" C3={'PASS' if d['C3_schema_pass'] else 'FAIL'}"
            elif 'n_non_debris_ratio' in d:
                extras = f" non_debris_ratio={d['n_non_debris_ratio']}"
            print(f"\n[{name}] imgs={d.get('n_images', d.get('n_images_unique'))} "
                  f"anns={d['n_annotations']} cats={d['n_categories']}"
                  f"{extras}")
    # C3 強制中斷（若失敗）
    assert out['inventory']['MDImageNet']['C3_schema_pass'], \
        "C3 SCHEMA FAIL: 34 類 id 不連續或命名不符"
    print("\n[OK] C3 schema assertion PASS")
