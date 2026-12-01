"""
通用化 MDImageNet 影像預縮放 v2
- 支援任意 max_edge (預設 2048)
- 維持 LANCZOS + JPEG Q90 高質量
- 4 workers 並行
- 確定性：seed=42
- 跳過已存在 + 非空檔
- 不覆寫既有的 images_resized (1024)
"""
import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from PIL import Image

# 路徑一律倉庫相對，並留環境變數覆寫點（說明見 docs/reproduction.md）
REPO_ROOT = Path(__file__).resolve().parents[2]

SEED = 42
DATA_ROOT = Path(os.environ.get("SEATRASH_DATA", str(REPO_ROOT / "data")))
RESEARCH_DATA = Path(os.environ.get(
    "SEATRASH_RESEARCH_DATA", str(REPO_ROOT / "research" / "data")))
SRC_DIR = RESEARCH_DATA / "MDImageNet/images"
QUALITY = 90

def process_one(args):
    src_path, dst_path, max_edge, quality = args
    try:
        if dst_path.exists() and dst_path.stat().st_size > 0:
            return ('skip', src_path, 0)
        with Image.open(src_path) as im:
            im.load()
            w, h = im.size
            if max(w, h) > max_edge:
                scale = max_edge / max(w, h)
                new_w, new_h = int(w * scale), int(h * scale)
                im = im.resize((new_w, new_h), Image.LANCZOS)
            if im.mode != 'RGB':
                im = im.convert('RGB')
            im.save(dst_path, 'JPEG', quality=quality, optimize=True)
            return ('ok', src_path, os.path.getsize(dst_path))
    except Exception as e:
        return ('err', src_path, str(e))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--max-edge', type=int, default=2048,
                        help='max edge (default 2048 for inference cache)')
    parser.add_argument('--dst-dir', type=str, default=None,
                        help='output dir name (default: images_<max_edge>)')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--quality', type=int, default=90)
    args = parser.parse_args()

    if args.dst_dir is None:
        args.dst_dir = f"images_{args.max_edge}"
    DST_DIR = SRC_DIR.parent / args.dst_dir
    MAX_EDGE = args.max_edge

    print("=" * 60)
    print(f"MDImageNet 預縮放 v2: max_edge={MAX_EDGE}, q{args.quality}")
    print(f"  src: {SRC_DIR}")
    print(f"  dst: {DST_DIR}")
    print("=" * 60)

    DST_DIR.mkdir(parents=True, exist_ok=True)
    src_files = sorted(SRC_DIR.glob('*.jpg')) + sorted(SRC_DIR.glob('*.jpeg'))
    print(f"  total files: {len(src_files)} (jpg + jpeg)")

    tasks = [(p, DST_DIR / p.name, MAX_EDGE, args.quality) for p in src_files]
    t0 = time.time()
    n_ok = n_skip = n_err = 0
    total_bytes = 0
    err_msgs = []
    last_print = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i, (status, path, info) in enumerate(ex.map(process_one, tasks, chunksize=32)):
            if status == 'ok':
                n_ok += 1
                total_bytes += info
            elif status == 'skip':
                n_skip += 1
            else:
                n_err += 1
                err_msgs.append((path, info))
            if (i + 1) - last_print >= 1000 or (i + 1) == len(src_files):
                elapsed = time.time() - t0
                rate = (i + 1) / elapsed
                eta = (len(src_files) - i - 1) / rate
                print(f"  [{i+1}/{len(src_files)}] {rate:.1f} img/s, "
                      f"ETA {eta/60:.1f} min, ok={n_ok} skip={n_skip} err={n_err}")
                last_print = i + 1

    elapsed = time.time() - t0
    print(f"\n  完成：")
    print(f"    ok: {n_ok}, skip: {n_skip}, err: {n_err}")
    print(f"    total output: {total_bytes/1e9:.2f} GB")
    print(f"    耗時: {elapsed/60:.1f} min")
    if err_msgs:
        print(f"    前 5 errors:")
        for p, msg in err_msgs[:5]:
            print(f"      {p.name}: {msg}")

if __name__ == "__main__":
    main()
