"""
Phase 0 Step 8a: build_contact_sheet.py
- 從指定 source / class 抽 N 個 instance box 拼成蒙太奇
- 輸出 docs/contact_sheets/<source>_<class>.png
- 確定性：seed=42
- 僅讀圖，不修改資料
- 用 PIL 讀圖再轉 cv2 (規避 OpenCV 對含中文路徑的讀圖 bug)
"""
import argparse
import json
import random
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
OUT_DIR = RESEARCH_DATA / "contact_sheets"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------- Source loaders (與 yolo2coco.py 介面一致) ----------
def load_roboflow(split: str = 'train') -> tuple:
    """回傳 (img_dir, annotations_list)"""
    base = RESEARCH_DATA / "marine-debris-yolo.v1i.coco"
    with open(base / split / "_annotations.coco.json", encoding='utf-8') as f:
        data = json.load(f)
    img_dir = base / split
    cat_id_to_name = {c['id']: c['name'] for c in data['categories']}
    return img_dir, data['images'], data['annotations'], cat_id_to_name

def load_seaclear() -> tuple:
    base = RESEARCH_DATA / "SeaClear/Seaclear Marine Debris Dataset"
    with open(base / "dataset.json", encoding='utf-8') as f:
        data = json.load(f)
    cat_id_to_name = {c['id']: c['name'] for c in data['categories']}
    # 建 filename → full path 對照（images 散落在 5 個子目錄的次子目錄）
    fname_to_path = {}
    for p in base.rglob('*.jpg'):
        fname_to_path[p.name] = p
    return base, data['images'], data['annotations'], cat_id_to_name, fname_to_path

def load_taco() -> tuple:
    import csv
    base = RESEARCH_DATA / "TACO/data"
    csv_path = RESEARCH_DATA / "TACO/meta_df.csv"
    rows = []
    with open(csv_path, encoding='utf-8') as f:
        r = csv.DictReader(f)
        for row in r:
            rows.append(row)
    cat_id_to_name = {int(row['cat_id']): row['cat_name'] for row in rows}
    return base, rows

# ---------- Montage builder ----------
def imread_as_bgr(p: Path):
    """用 PIL 讀圖（支援中文路徑），轉 BGR ndarray"""
    try:
        pil = PILImage.open(p).convert('RGB')
        arr = np.array(pil)  # RGB
        return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    except Exception:
        return None

def make_montage(boxes: list, title: str, out_path: Path, grid: tuple = (6, 8)) -> None:
    """boxes: list of np.ndarray (BGR cropped)"""
    cols, rows = grid
    cell_w, cell_h = 200, 200
    margin = 5
    title_h = 40

    canvas_w = cols * (cell_w + margin) + margin
    canvas_h = rows * (cell_h + margin) + margin + title_h
    canvas = np.full((canvas_h, canvas_w, 3), 240, dtype=np.uint8)

    # Title
    cv2.putText(canvas, title, (margin, title_h - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)

    for i, bgr in enumerate(boxes):
        if i >= cols * rows:
            break
        r, c = divmod(i, cols)
        x = margin + c * (cell_w + margin)
        y = title_h + margin + r * (cell_h + margin)
        if bgr is None:
            continue
        try:
            h, w = bgr.shape[:2]
            scale = min(cell_w / w, cell_h / h)
            new_w, new_h = int(w * scale), int(h * scale)
            resized = cv2.resize(bgr, (new_w, new_h))
            # center
            cx = x + (cell_w - new_w) // 2
            cy = y + (cell_h - new_h) // 2
            canvas[cy:cy+new_h, cx:cx+new_w] = resized
            cv2.rectangle(canvas, (x, y), (x+cell_w, y+cell_h), (100, 100, 100), 1)
        except Exception as e:
            cv2.putText(canvas, f"ERR: {e}", (x+5, y+20),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)

    # OpenCV imwrite 對含中文路徑在 Windows 上會 silent fail
    # 改用 PIL save
    from PIL import Image as PILImage
    pil_img = PILImage.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    pil_img.save(str(out_path))
    if not out_path.exists():
        print(f"    [FATAL] file does not exist after write: {out_path}")
        raise RuntimeError("PIL save but file not found")
    print(f"    [OK] {out_path}  ({len(boxes)} boxes, size={canvas.shape})")

# ---------- Main ----------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', required=True, choices=['Roboflow', 'SeaClear', 'TACO'])
    parser.add_argument('--class-id', type=int, default=None,
                        help='Source 內部 cat_id；若指定則覆蓋 --class-name')
    parser.add_argument('--class-name', default=None,
                        help='Source 內部類別名（Roboflow/SeaClear 用此）')
    parser.add_argument('--n', type=int, default=48)
    parser.add_argument('--split', default='train')
    args = parser.parse_args()

    rng = random.Random(SEED)
    boxes = []

    if args.source == 'Roboflow':
        img_dir, images, anns, cat_id_to_name = load_roboflow(args.split)
        target_cat = args.class_id if args.class_id is not None else \
            {v: k for k, v in cat_id_to_name.items()}.get(args.class_name)
        if target_cat is None:
            print(f"class not found in Roboflow {args.split}: id={args.class_id} name={args.class_name}")
            return
        # id_to_file
        id_to_file = {im['id']: im['file_name'] for im in images}
        # 取該類所有 ann
        cls_anns = [a for a in anns if a['category_id'] == target_cat]
        rng.shuffle(cls_anns)
        print(f"    {args.source}.{cat_id_to_name[target_cat]} (id={target_cat}): {len(cls_anns)} instances, 取 {min(args.n, len(cls_anns))}")

        for a in cls_anns[:args.n]:
            fn = id_to_file.get(a['image_id'])
            if not fn:
                continue
            p = img_dir / fn
            if not p.exists():
                continue
            img = imread_as_bgr(p)
            if img is None:
                continue
            x, y, w, h = a['bbox']
            x, y, w, h = int(x), int(y), int(w), int(h)
            crop = img[y:y+h, x:x+w]
            if crop.size > 0:
                boxes.append(crop)
        title = f"Roboflow.{cat_id_to_name[target_cat]} ({len(cls_anns)} total)"
        out_path = OUT_DIR / f"Roboflow_{cat_id_to_name[target_cat]}.png"

    elif args.source == 'SeaClear':
        base, images, anns, cat_id_to_name, fname_to_path = load_seaclear()
        target_cat = args.class_id if args.class_id is not None else \
            {v: k for k, v in cat_id_to_name.items()}.get(args.class_name)
        if target_cat is None:
            print(f"class not found in SeaClear: id={args.class_id} name={args.class_name}")
            return
        id_to_file = {im['id']: im['file_name'] for im in images}
        cls_anns = [a for a in anns if a['category_id'] == target_cat]
        rng.shuffle(cls_anns)
        print(f"    {args.source}.{cat_id_to_name[target_cat]} (id={target_cat}): {len(cls_anns)} instances, 取 {min(args.n, len(cls_anns))}")

        for a in cls_anns[:args.n]:
            fn = id_to_file.get(a['image_id'])
            if not fn:
                continue
            p = fname_to_path.get(fn)
            if p is None or not p.exists():
                continue
            img = imread_as_bgr(p)
            if img is None:
                continue
            x, y, w, h = a['bbox']
            x, y, w, h = int(x), int(y), int(w), int(h)
            crop = img[y:y+h, x:x+w]
            if crop.size > 0:
                boxes.append(crop)
        title = f"SeaClear.{cat_id_to_name[target_cat]} ({len(cls_anns)} total)"
        out_path = OUT_DIR / f"SeaClear_{cat_id_to_name[target_cat]}.png"

    elif args.source == 'TACO':
        # TACO cat_name 對應；TACO 為 CSV 格式，bbox 已是 COCO 格式
        import csv
        csv_path = RESEARCH_DATA / "TACO/meta_df.csv"
        rows = []
        with open(csv_path, encoding='utf-8') as f:
            r = csv.DictReader(f)
            for row in r:
                rows.append(row)
        # 找該 cat_name 的所有 ann
        target_name = args.class_name
        if not target_name:
            print("TACO needs --class-name")
            return
        cls_rows = [row for row in rows if row['cat_name'] == target_name]
        rng.shuffle(cls_rows)
        print(f"    TACO.{target_name}: {len(cls_rows)} instances, 取 {min(args.n, len(cls_rows))}")

        base = RESEARCH_DATA / "TACO/data"
        for row in cls_rows[:args.n]:
            fn = row['img_file']
            p = base / fn
            if not p.exists():
                continue
            img = imread_as_bgr(p)
            if img is None:
                continue
            x, y, w, h = float(row['x']), float(row['y']), float(row['width']), float(row['height'])
            x, y, w, h = int(x), int(y), int(w), int(h)
            crop = img[y:y+h, x:x+w]
            if crop.size > 0:
                boxes.append(crop)
        title = f"TACO.{target_name} ({len(cls_rows)} total)"
        out_path = OUT_DIR / f"TACO_{target_name}.png"

    if not boxes:
        print(f"    [WARN] no boxes found for {args.source}.{args.class_id or args.class_name}")
        return
    make_montage(boxes, title, out_path)

if __name__ == "__main__":
    main()
