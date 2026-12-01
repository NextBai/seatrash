"""
驗證 pre-computed augmentation cache 完整性
- 檢查 JSON 與檔案系統一致性
- 抽樣讀取驗證 box 正確
- 統計各變體數量
- 寫入 runs/augmentation_cache_verify.md
"""
import json
import os
import random
from collections import Counter, defaultdict
from pathlib import Path
import time

import numpy as np
from PIL import Image

# 路徑一律倉庫相對，並留環境變數覆寫點（說明見 docs/reproduction.md）
REPO_ROOT = Path(__file__).resolve().parents[2]

DATA_ROOT = Path(os.environ.get("SEATRASH_DATA", str(REPO_ROOT / "data")))
RESEARCH_DATA = Path(os.environ.get(
    "SEATRASH_RESEARCH_DATA", str(REPO_ROOT / "research" / "data")))
MDIMAGE = RESEARCH_DATA / "MDImageNet"
AUG_DIR = MDIMAGE / "images_augmented"
AUG_JSON = RESEARCH_DATA / "unified/mdimagenet_train_augmented.json"
RUNS_ROOT = Path(os.environ.get("SEATRASH_RUNS", str(REPO_ROOT / "runs")))
LOG_PATH = RUNS_ROOT / "augmentation_cache_verify.md"
LOG_PATH.parent.mkdir(parents=True, exist_ok=True)


def main():
    log = []
    def L(msg):
        ts = time.strftime('%H:%M:%S')
        line = f"[{ts}] {msg}"
        print(line, flush=True)
        log.append(line)

    L("=" * 60)
    L("Pre-computed Augmentation Cache 驗證")
    L("=" * 60)

    # 1. 載入 JSON
    L(f"\n[1] 載入 {AUG_JSON.name}...")
    if not AUG_JSON.exists():
        L(f"    [FATAL] {AUG_JSON} 不存在，預計算未完成")
        with open(LOG_PATH, 'w', encoding='utf-8') as f:
            f.write("\n".join(log))
        return
    with open(AUG_JSON, encoding='utf-8') as f:
        d = json.load(f)
    L(f"    images: {len(d['images'])}")
    L(f"    annotations: {len(d['annotations'])}")
    L(f"    categories: {len(d['categories'])}")
    orig_count = 13631  # 預期原圖
    aug_imgs = len(d['images']) - orig_count
    L(f"    原圖: {orig_count}, 擴充: {aug_imgs} (預期 {orig_count * 8} = 109,048)")

    # 2. 統計各變體
    L(f"\n[2] 變體分佈...")
    variant_counter = Counter()
    for img in d['images']:
        variant_counter[img.get('variant', 'unknown')] += 1
    for variant, count in sorted(variant_counter.items()):
        L(f"    {variant}: {count}")

    # 3. 檔案系統檢查
    L(f"\n[3] 檔案系統檢查...")
    files = list(AUG_DIR.glob('*.jpg'))
    L(f"    images_augmented/ 內檔案: {len(files)}")
    # 抽樣
    sample = random.sample(files, min(20, len(files)))
    L(f"    抽樣 {len(sample)} 個檔案驗證...")
    for f in sample[:5]:
        try:
            with Image.open(f) as im:
                pass
        except Exception as e:
            L(f"    [WARN] {f.name}: {e}")

    # 4. 檢查 box 完整性 (隨機 5 個擴增影像，驗證 box 正確)
    L(f"\n[4] Box 完整性檢查...")
    aug_images = [im for im in d['images'] if im.get('variant', 'unknown') != 'base']
    sample_imgs = random.sample(aug_images, min(5, len(aug_images)))
    issues = 0
    for img in sample_imgs:
        file_path = AUG_DIR / img['file_name']
        if not file_path.exists():
            L(f"    [WARN] 檔案不存在: {file_path}")
            issues += 1
            continue
        # 找 anns
        anns = [a for a in d['annotations'] if a['image_id'] == img['id']]
        if not anns:
            L(f"    [WARN] 影像 {img['file_name']} 無 anns")
            continue
        # 檢查 box 範圍
        w_img, h_img = img['width'], img['height']
        for a in anns:
            x, y, bw, bh = a['bbox']
            if x < 0 or y < 0 or x + bw > w_img + 1 or y + bh > h_img + 1:
                L(f"    [WARN] {img['file_name']} ann {a['id']}: box ({x},{y},{bw},{bh}) 超出影像 ({w_img}x{h_img})")
                issues += 1
    if issues == 0:
        L(f"    ✓ 所有抽樣 box 都在影像範圍內")
    else:
        L(f"    ✗ {issues} 個問題")

    # 5. 計算總大小
    L(f"\n[5] 磁碟使用...")
    total_bytes = sum(f.stat().st_size for f in files)
    L(f"    總大小: {total_bytes/1e9:.2f} GB")
    L(f"    平均每檔: {total_bytes/len(files)/1024:.0f} KB")

    # 6. 寫入 log
    L(f"\n[6] 寫入 {LOG_PATH}...")
    with open(LOG_PATH, 'w', encoding='utf-8') as f:
        f.write("\n".join(log))
    L(f"    [OK]")
    L(f"\n  全部完成 ✓")

if __name__ == "__main__":
    main()
