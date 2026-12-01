"""
Dense Copy-Paste v2: U²-Net mask-based, train-split-only.
Extracts tail-class objects with 10% bbox expansion, runs U²-Net for instance mask,
pastes onto backgrounds from train split only.

Usage: python scripts/dense_copy_paste.py --target 800 --seed 42
"""
import json
import os
import random
import argparse
import numpy as np
import cv2
from pathlib import Path
from collections import defaultdict, Counter
from copy import deepcopy
from PIL import Image
from rembg import remove, new_session

# 路徑一律倉庫相對，並留環境變數覆寫點（說明見 docs/reproduction.md）
REPO_ROOT = Path(__file__).resolve().parents[3]
DATA_ROOT = Path(os.environ.get("SEATRASH_DATA", str(REPO_ROOT / "data")))
RESEARCH_DATA = Path(os.environ.get(
    "SEATRASH_RESEARCH_DATA", str(REPO_ROOT / "research" / "data")))
CONFIGS = REPO_ROOT / "configs"
SPLIT_IDS = CONFIGS / "splits"  # split_train.json / split_val.json / seaclear_image_index.txt

U2NET_SESSION = None
_MASK_CACHE = {}  # (img_path, bbox_tuple) -> (crop, alpha)


def get_u2net_session():
    global U2NET_SESSION
    if U2NET_SESSION is None:
        U2NET_SESSION = new_session("u2net")
    return U2NET_SESSION


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save_json(data, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f)


def load_split(name):
    return set(load_json(SPLIT_IDS / f"split_{name}.json"))


def extract_mask_u2net(img_bgr, bbox, expand_ratio=0.1):
    """Extract object with 10% expanded bbox, run U²-Net, return crop + alpha mask.
    Results are cached per (img_path, bbox) to avoid redundant inference."""
    h_img, w_img = img_bgr.shape[:2]
    x, y, w, h = [int(v) for v in bbox]

    # Expand bbox by 10%
    ex = int(w * expand_ratio)
    ey = int(h * expand_ratio)
    x1 = max(0, x - ex)
    y1 = max(0, y - ey)
    x2 = min(w_img, x + w + ex)
    y2 = min(h_img, y + h + ey)

    crop_bgr = img_bgr[y1:y2, x1:x2]
    if crop_bgr.size == 0:
        return None, None

    # U²-Net expects RGB PIL Image
    crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(crop_rgb)
    session = get_u2net_session()
    result = remove(pil_img, session=session)
    result_np = np.array(result)  # RGBA

    alpha = result_np[:, :, 3]  # 0-255
    crop_out = crop_bgr.copy()

    return crop_out, alpha


def get_object_crop(obj):
    """Get crop+alpha for an object, using cache for U²-Net results."""
    cache_key = (obj["img_path"], tuple(int(v) for v in obj["bbox"]))
    if cache_key in _MASK_CACHE:
        crop, alpha = _MASK_CACHE[cache_key]
        return crop.copy(), alpha.copy()

    src_img = cv2.imread(obj["img_path"])
    if src_img is None:
        return None, None

    if obj.get("seg") and len(obj["seg"]) > 0:
        h = obj.get("img_h") or src_img.shape[0]
        w = obj.get("img_w") or src_img.shape[1]
        crop, alpha = extract_with_coco_mask(src_img, obj["bbox"], obj["seg"], h, w)
    else:
        crop, alpha = extract_mask_u2net(src_img, obj["bbox"])

    if crop is not None and alpha is not None:
        _MASK_CACHE[cache_key] = (crop.copy(), alpha.copy())

    return crop, alpha


def coco_seg_to_mask(segmentation, h, w):
    """Convert COCO polygon segmentation to binary mask (0/255)."""
    mask = np.zeros((h, w), dtype=np.uint8)
    for poly in segmentation:
        pts = np.array(poly, dtype=np.int32).reshape(-1, 2)
        cv2.fillPoly(mask, [pts], 255)
    return mask


def extract_with_coco_mask(img_bgr, bbox, segmentation, img_h, img_w, expand_ratio=0.1):
    """For TACO/SeaClear objects that already have segmentation polygons."""
    h_img, w_img = img_bgr.shape[:2]
    x, y, w, h = [int(v) for v in bbox]

    ex = int(w * expand_ratio)
    ey = int(h * expand_ratio)
    x1 = max(0, x - ex)
    y1 = max(0, y - ey)
    x2 = min(w_img, x + w + ex)
    y2 = min(h_img, y + h + ey)

    crop_bgr = img_bgr[y1:y2, x1:x2]
    if crop_bgr.size == 0:
        return None, None

    full_mask = coco_seg_to_mask(segmentation, img_h, img_w)
    alpha = full_mask[y1:y2, x1:x2]
    return crop_bgr.copy(), alpha


def paste_object(bg_img, crop, alpha, scale_range=(0.5, 1.5)):
    """Paste crop onto background with alpha blending at random position/scale."""
    h_bg, w_bg = bg_img.shape[:2]
    h_crop, w_crop = crop.shape[:2]

    scale = random.uniform(*scale_range)
    new_h = int(h_crop * scale)
    new_w = int(w_crop * scale)
    new_h = max(10, min(new_h, h_bg - 10))
    new_w = max(10, min(new_w, w_bg - 10))

    crop_r = cv2.resize(crop, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    alpha_r = cv2.resize(alpha, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    max_x = w_bg - new_w
    max_y = h_bg - new_h
    if max_x <= 0 or max_y <= 0:
        return None

    px = random.randint(0, max_x)
    py = random.randint(0, max_y)

    alpha_f = (alpha_r.astype(np.float32) / 255.0)[..., None]
    roi = bg_img[py:py+new_h, px:px+new_w].astype(np.float32)
    blended = (crop_r.astype(np.float32) * alpha_f + roi * (1 - alpha_f)).astype(np.uint8)
    bg_img[py:py+new_h, px:px+new_w] = blended

    return [px, py, new_w, new_h]


def augment_crop(crop, alpha):
    """Random flip + color jitter."""
    if random.random() > 0.5:
        crop = cv2.flip(crop, 1)
        alpha = cv2.flip(alpha, 1)
    if random.random() > 0.3:
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 1] *= random.uniform(0.7, 1.3)
        hsv[:, :, 2] *= random.uniform(0.7, 1.3)
        hsv = np.clip(hsv, 0, 255).astype(np.uint8)
        crop = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    return crop, alpha


def build_object_pool(orig_data, taco, seaclear, map_cfg, tail_ids, train_ids):
    """Build pool from train-split-only sources."""
    pool = defaultdict(list)
    img_dir_md = RESEARCH_DATA / "MDImageNet/images"

    # MDImageNet (train split only, no segmentation -> will use U²-Net)
    img_lookup = {img["id"]: img for img in orig_data["images"]}
    for ann in orig_data["annotations"]:
        cid = ann["category_id"]
        if cid in tail_ids and ann["image_id"] in train_ids:
            img = img_lookup[ann["image_id"]]
            pool[cid].append({
                "img_path": str(img_dir_md / img["filename"]),
                "bbox": ann["bbox"],
                "src": "mdimgnet"
            })

    # TACO (has segmentation)
    taco_map = {int(k): v for k, v in map_cfg["taco_to_mdimgnet"].items()}
    img_lookup_taco = {img["id"]: img for img in taco["images"]}
    for ann in taco["annotations"]:
        mapped = taco_map.get(ann["category_id"])
        if mapped is not None and mapped in tail_ids:
            img = img_lookup_taco[ann["image_id"]]
            img_path = RESEARCH_DATA / "TACO/data" / img["file_name"]
            pool[mapped].append({
                "img_path": str(img_path),
                "bbox": ann["bbox"],
                "seg": ann.get("segmentation", []),
                "img_h": img.get("height", 0),
                "img_w": img.get("width", 0),
                "src": "taco"
            })

    # SeaClear (has segmentation)
    sc_map = {int(k): v for k, v in map_cfg["seaclear_to_mdimgnet"].items()}
    img_lookup_sc = {img["id"]: img for img in seaclear["images"]}
    index_file = SPLIT_IDS / "seaclear_image_index.txt"
    sc_base = RESEARCH_DATA / "SeaClear/Seaclear Marine Debris Dataset"
    path_index = {}
    with open(index_file, encoding="utf-8") as f:
        for line in f:
            rel = line.strip().lstrip("./")
            path_index[os.path.basename(rel)] = str(sc_base / rel)

    for ann in seaclear["annotations"]:
        mapped = sc_map.get(ann["category_id"])
        if mapped is not None and mapped in tail_ids:
            img = img_lookup_sc.get(ann["image_id"])
            if img is None:
                continue
            img_path = path_index.get(img["file_name"])
            if img_path is None:
                continue
            pool[mapped].append({
                "img_path": img_path,
                "bbox": ann["bbox"],
                "seg": ann.get("segmentation", []),
                "img_h": img.get("height", 0),
                "img_w": img.get("width", 0),
                "src": "seaclear"
            })

    return pool


def run_dense_cp(target_count=800, seed=42, max_paste_per_bg=5):
    random.seed(seed)
    np.random.seed(seed)

    ds_cfg = load_json(CONFIGS / "dataset_config.json")
    map_cfg = load_json(CONFIGS / "class_mapping.json")
    tail_ids = set(ds_cfg["tail_classes"]["ids"])
    train_ids = load_split("train")

    print("Loading datasets...")
    orig = load_json(RESEARCH_DATA / "MDImageNet/train_label.json")
    taco = load_json(RESEARCH_DATA / "TACO/data" / "annotations.json")
    sc_path = RESEARCH_DATA / "SeaClear/Seaclear Marine Debris Dataset" / "dataset.json"
    seaclear = load_json(sc_path)

    print("Building object pool (train split only)...")
    pool = build_object_pool(orig, taco, seaclear, map_cfg, tail_ids, train_ids)
    for cid in sorted(tail_ids):
        name = ds_cfg["categories"][cid]["name"]
        print(f"  {cid:>2} {name:<30} {len(pool[cid]):>4} sources")

    # Background images: train split only, excluding those with tail classes
    tail_img_ids = set()
    for ann in orig["annotations"]:
        if ann["category_id"] in tail_ids:
            tail_img_ids.add(ann["image_id"])
    bg_candidates = [img for img in orig["images"]
                     if img["id"] in train_ids and img["id"] not in tail_img_ids]
    random.shuffle(bg_candidates)
    bg_candidates = bg_candidates[:2000]
    print(f"  Backgrounds: {len(bg_candidates)}")

    # Current counts in train split
    train_anns = [a for a in orig["annotations"] if a["image_id"] in train_ids]
    train_counts = Counter(a["category_id"] for a in train_anns)

    out_dir = RESEARCH_DATA / "dense_cp_augmented"
    out_img_dir = out_dir / "images"
    # Clear old output
    if out_img_dir.exists():
        import shutil
        shutil.rmtree(out_img_dir)
    out_img_dir.mkdir(parents=True, exist_ok=True)

    img_dir_md = RESEARCH_DATA / "MDImageNet/images"
    new_images = []
    new_annotations = []
    ann_id_start = max(a["id"] for a in orig["annotations"]) + 1
    img_counter = 0
    sample_indices = set()

    total_needed = sum(max(0, target_count - train_counts.get(cid, 0)) for cid in tail_ids)
    print(f"\nTotal annotations to generate: {total_needed}")

    for cid in sorted(tail_ids):
        needed = target_count - train_counts.get(cid, 0)
        if needed <= 0:
            continue
        obj_pool = pool[cid]
        if not obj_pool:
            print(f"  WARNING: class {cid} empty pool, skip")
            continue

        name = ds_cfg["categories"][cid]["name"]
        print(f"\n  Class {cid} ({name}): need {needed}, pool={len(obj_pool)}")
        generated = 0
        attempts = 0
        max_attempts = needed * 4

        while generated < needed and attempts < max_attempts:
            attempts += 1
            bg_info = random.choice(bg_candidates)
            bg_path = img_dir_md / bg_info["filename"]
            bg_img = cv2.imread(str(bg_path))
            if bg_img is None:
                continue

            n_paste = random.randint(1, min(max_paste_per_bg, needed - generated))
            pasted_bboxes = []

            for _ in range(n_paste):
                obj = random.choice(obj_pool)

                crop, alpha = get_object_crop(obj)
                if crop is None or alpha is None:
                    continue
                if crop.size == 0 or alpha.max() == 0:
                    continue

                crop, alpha = augment_crop(crop, alpha)
                bbox = paste_object(bg_img, crop, alpha)
                if bbox is not None:
                    pasted_bboxes.append(bbox)

            if not pasted_bboxes:
                continue

            fname = f"dcp_{cid:02d}_{img_counter:06d}.jpg"
            cv2.imwrite(str(out_img_dir / fname), bg_img)
            h_bg, w_bg = bg_img.shape[:2]
            img_id = f"dcp_{img_counter:08x}"

            new_images.append({
                "id": img_id,
                "filename": fname,
                "width": w_bg,
                "height": h_bg,
                "is_aug": True
            })

            for bbox in pasted_bboxes:
                new_annotations.append({
                    "id": ann_id_start,
                    "image_id": img_id,
                    "category_id": cid,
                    "bbox": bbox,
                    "area": bbox[2] * bbox[3],
                    "iscrowd": 0,
                    "segmentation": [],
                    "is_aug": True
                })
                ann_id_start += 1
                generated += 1

            img_counter += 1

            if generated % 50 == 0:
                print(f"    {generated}/{needed}")

        print(f"    Done: {generated}/{needed}")

    # Sample 30 for review
    sample_dir = RESEARCH_DATA / "cp_samples"
    sample_dir.mkdir(parents=True, exist_ok=True)
    all_aug_fnames = [img["filename"] for img in new_images]
    samples = random.sample(all_aug_fnames, min(30, len(all_aug_fnames)))
    for fname in samples:
        src = out_img_dir / fname
        dst = sample_dir / fname
        if src.exists():
            import shutil
            shutil.copy2(src, dst)
    print(f"\n  Sampled {len(samples)} images to {sample_dir}")

    # Build merged train JSON (original train + augmented)
    train_images = [img for img in orig["images"] if img["id"] in train_ids]
    train_annotations = [a for a in orig["annotations"] if a["image_id"] in train_ids]
    merged_train = {
        "categories": orig["categories"],
        "images": train_images + new_images,
        "annotations": train_annotations + new_annotations,
    }

    # Build val JSON (original val only)
    val_ids = load_split("val")
    val_images = [img for img in orig["images"] if img["id"] in val_ids]
    val_annotations = [a for a in orig["annotations"] if a["image_id"] in val_ids]
    merged_val = {
        "categories": orig["categories"],
        "images": val_images,
        "annotations": val_annotations,
    }

    splits_dir = DATA_ROOT / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)
    save_json(merged_train, splits_dir / "train_dcp.json")
    save_json(merged_val, splits_dir / "val.json")

    print(f"\n=== Results ===")
    print(f"Train: {len(merged_train['images'])} images, {len(merged_train['annotations'])} annotations")
    print(f"Val:   {len(merged_val['images'])} images, {len(merged_val['annotations'])} annotations")
    print(f"Augmented images: {len(new_images)}")
    print(f"Augmented annotations: {len(new_annotations)}")

    # Final tail class check
    final_train_counts = Counter(a["category_id"] for a in merged_train["annotations"])
    print(f"\nTail class counts (train):")
    for cid in sorted(tail_ids):
        name = ds_cfg["categories"][cid]["name"]
        print(f"  {cid:>2} {name:<30} {final_train_counts[cid]:>5}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", type=int, default=800)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-paste", type=int, default=5)
    args = parser.parse_args()
    run_dense_cp(target_count=args.target, seed=args.seed, max_paste_per_bg=args.max_paste)
