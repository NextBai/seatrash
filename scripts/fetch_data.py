#!/usr/bin/env python3
"""fetch_data.py — SeaTrash 訓練／評估所需資產的取得與驗證。

設計原則
--------
1. **不編造連結**。本腳本的行為由 `data/MANIFEST.json` 驅動：只有
   `url_verified: true` 的條目會真的下載；其餘只印出指引與授權提醒。
2. **可中斷重跑**。下載寫入 `.part` 後改名；SHA256 相符即跳過。
3. **授權只標示、不干預下載判斷**。`license_osi_approved` 欄位（語意見
   `data/MANIFEST.json` 的 policy 區）僅用於列示與指引。資料集一律不由本腳本
   自動抓取（原因見 1：無公開直連或授權需自行同意），所以授權狀態不明的來源
   （SeaClear、Roboflow、競賽測試集）只會被標成 OSI ✗／? 並提醒查核，
   `--include-unverified-license` 是預留旗標，目前不改變任何行為。

用法
----
    python scripts/fetch_data.py --list                 # 列出全部條目與狀態
    python scripts/fetch_data.py --verify-only          # 只算 SHA256 並比對
    python scripts/fetch_data.py --weights              # 抓可驗證的外部預訓練權重
    python scripts/fetch_data.py --guide                # 印出資料集取得指引
    python scripts/fetch_data.py --mkdirs               # 建立預期目錄結構
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = REPO_ROOT / "data" / "MANIFEST.json"
CHUNK = 1 << 20
USER_AGENT = "SeaTrash-research-fetch/1.0"


def load_manifest() -> dict:
    with open(MANIFEST_PATH, encoding="utf-8") as f:
        return json.load(f)


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def status_of(rel_path: str, expect_bytes: int | None, expect_sha: str | None) -> str:
    p = REPO_ROOT / rel_path
    if not p.exists():
        return "missing"
    if expect_bytes is not None and p.stat().st_size != expect_bytes:
        return "size-mismatch"
    if expect_sha is not None and sha256_of(p) != expect_sha:
        return "sha256-mismatch"
    return "ok"


def download(url: str, dest: Path) -> bool:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"  ↓ {url}\n    → {dest.relative_to(REPO_ROOT).as_posix()}")
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=60) as resp, tmp.open("wb") as out:
            total = int(resp.headers.get("Content-Length") or 0)
            done = 0
            while True:
                block = resp.read(CHUNK)
                if not block:
                    break
                out.write(block)
                done += len(block)
                if total:
                    print(f"\r    {done / 1e6:.0f}/{total / 1e6:.0f} MB", end="", flush=True)
        print()
    except (urllib.error.URLError, OSError) as exc:
        print(f"    [FAIL] {exc}")
        if tmp.exists():
            tmp.unlink()
        return False
    tmp.replace(dest)
    return True


def iter_verifiable(man: dict):
    """所有帶 URL 且 url_verified 的檔案條目（預訓練權重）。"""
    for item in man.get("external_weights", []):
        if item.get("url_verified") and item.get("url") and item.get("expected_path"):
            yield item


def cmd_weights(man: dict) -> int:
    rc = 0
    for item in iter_verifiable(man):
        rel = item["expected_path"]
        st = status_of(rel, item.get("bytes"), item.get("sha256"))
        if st == "ok":
            print(f"[skip] {rel} 已存在且 SHA256 相符")
            continue
        print(f"[get ] {item['name']}（目前狀態：{st}）")
        if not download(item["url"], REPO_ROOT / rel):
            rc = 1
            continue
        st2 = status_of(rel, item.get("bytes"), item.get("sha256"))
        if st2 != "ok":
            print(f"    [FAIL] 下載後驗證為 {st2}，請確認來源版本")
            rc = 1
        else:
            print("    [OK] SHA256 相符")
    return rc


def cmd_verify(man: dict) -> int:
    rows = []
    for group in ("external_weights", "project_weights_not_shipped_here"):
        for item in man.get(group, []):
            rel = item.get("expected_path")
            if rel:
                rows.append((rel, status_of(rel, item.get("bytes"), item.get("sha256"))))
    for d in man.get("datasets", []):
        lf = d.get("label_file")
        if lf:
            rows.append((lf["path"], status_of(lf["path"], lf.get("bytes"), lf.get("sha256"))))
    width = max(len(r) for r, _ in rows) if rows else 0
    bad = 0
    for rel, st in rows:
        mark = "OK  " if st == "ok" else "----"
        if st != "ok":
            bad += 1
        print(f"{mark} {rel.ljust(width)}  {st}")
    print(f"\n檢查 {len(rows)} 檔，不符 {bad} 檔（資料集影像與衍生檔需另行取得／重建，見 --guide）")
    return 0


def cmd_list(man: dict) -> int:
    print("== 資料集 ==")
    for d in man.get("datasets", []):
        lic = d.get("license", "?")
        osi = d.get("license_osi_approved")
        osi_txt = {"true": "OSI ✓", "false": "OSI ✗", "none": "OSI ?"}[str(osi).lower()]
        print(f"  {d['name']}\n    授權：{lic}（{osi_txt}）  取得驗證：{d.get('url_verified')}")
        print(f"    角色：{d.get('role')}")
    print("\n== 外部權重 ==")
    for w in man.get("external_weights", []):
        print(f"  {w['name']}  {w.get('license')}  url_verified={w.get('url_verified')}")
    print("\n== 本專案訓練產出權重（不隨 GitHub 倉附上）==")
    for w in man.get("project_weights_not_shipped_here", []):
        print(f"  {w['name']}  {w['bytes'] / 1e6:.1f} MB")
    return 0


def cmd_guide(man: dict) -> int:
    print(GUIDE)
    print("\n== 逐源指引（取自 MANIFEST）==")
    for d in man.get("datasets", []):
        print(f"\n[{d['name']}]")
        print(f"  角色    : {d['role']}")
        print(f"  授權    : {d.get('license')}")
        if d.get("homepage"):
            verified = "本倉已驗證" if d.get("url_verified") else "未經本倉驗證，請自行確認"
            print(f"  首頁    : {d['homepage']}  ({verified})")
        else:
            print("  首頁    : 留存資產未記錄來源 URL（刻意不編造）")
        print(f"  取得方式: {d.get('acquisition', '需自行取得後放入 expected_paths')}")
        for k, v in (d.get("expected_paths") or {}).items():
            print(f"  預期位置: {k} → {v}")
    return 0


def cmd_mkdirs() -> int:
    dirs = [
        "data/splits/images/train",
        "data/splits/images/val",
        "data/test_dataset/prelim test set",
        "models/dfine/weights/pretrained",
        "models/ecdet/weights/pretrained",
        "models/rfdetr/weights",
        "research/data/MDImageNet/images",
        "research/data/unified",
        "research/data/external_dense_cp_bank/objects",
        "research/data/SeaClear",
        "research/data/TACO",
        "research/checkpoints/sam2_hiera_large",
        "runs",
    ]
    for rel in dirs:
        p = REPO_ROOT / rel
        p.mkdir(parents=True, exist_ok=True)
        keep = p / ".gitkeep"
        if not any(p.iterdir()):
            keep.touch()
    print(f"建立 {len(dirs)} 個預期目錄（空目錄補 .gitkeep）")
    return 0


GUIDE = """SeaTrash 資料流（由左到右為依賴順序）

  1. MDImageNet（CC BY 4.0，唯一訓練集）
     → 官網註冊下載 → 放進 research/data/MDImageNet/
  2. 外部物件來源（TACO / SeaClear / Roboflow）
     → 只供 Dense Copy-Paste 圖庫，不進入訓練標註
  3. 衍生檔（unified split、增強索引、Dense CP bank）
     → 由 research/scripts/ 重建，不隨倉附上
  4. 預訓練權重（Apache-2.0，有公開直連）
     → python scripts/fetch_data.py --weights
  5. 本專案訓練出的三支 LIVE 權重
     → 見 models/README.md（Hugging Face）

授權提醒：SeaClear 與競賽測試集的授權狀態在留存資產中查無原文，
本腳本不會代你下載這兩者；若你已自行確認授權，手動放入即可。"""


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--weights", action="store_true", help="下載 MANIFEST 中可驗證的外部預訓練權重")
    g.add_argument("--verify-only", action="store_true", help="只驗證本機現有檔案的大小與 SHA256")
    g.add_argument("--list", action="store_true", help="列出 MANIFEST 全部條目")
    g.add_argument("--guide", action="store_true", help="印出資料取得指引")
    g.add_argument("--mkdirs", action="store_true", help="建立預期目錄結構")
    ap.add_argument("--include-unverified-license", action="store_true",
                    help="預留：目前無任何可自動下載的未驗證授權來源，此旗標不會改變行為")
    args = ap.parse_args(argv)

    if not MANIFEST_PATH.exists():
        print(f"[FATAL] 找不到 {MANIFEST_PATH}", file=sys.stderr)
        return 2
    man = load_manifest()

    if args.include_unverified_license:
        print("[NOTE] 本專案沒有可自動下載的未驗證授權來源；此旗標僅為未來擴充預留。")
    if args.weights:
        return cmd_weights(man)
    if args.verify_only:
        return cmd_verify(man)
    if getattr(args, "list"):
        return cmd_list(man)
    if args.guide:
        return cmd_guide(man)
    if args.mkdirs:
        return cmd_mkdirs()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
