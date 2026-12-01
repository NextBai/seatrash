"""LIVE 切分契約：`configs/splits/` 是本倉唯一隨附的「資料」，所以要能自證。

split_train.json / split_val.json 是權威切分（13,615 + 1,512 = 15,127，無重疊），
訓練與評估設定直接指向 `data/splits/`。本檔驗三件事：
數量對、互斥對、與 MANIFEST 記錄的索引數對。
"""
from __future__ import annotations

import json

from _contract import REPO_ROOT, load_json, sha256_of

TRAIN = "configs/splits/split_train.json"
VAL = "configs/splits/split_val.json"
SEACLEAR_INDEX = "configs/splits/seaclear_image_index.txt"


def _ids(rel: str) -> list[str]:
    data = json.loads((REPO_ROOT / rel).read_text(encoding="utf-8"))
    assert isinstance(data, list), f"{rel} 預期是 id 清單"
    return data


def test_live_split_sizes_and_disjointness():
    train, val = _ids(TRAIN), _ids(VAL)
    assert len(train) == 13615
    assert len(val) == 1512
    assert len(set(train)) == len(train), "train 清單有重複 id"
    assert len(set(val)) == len(val), "val 清單有重複 id"
    assert not (set(train) & set(val)), "LIVE 切分的 train/val 不可重疊"
    assert len(train) + len(val) == load_json("configs/dataset_config.json")["dataset"]["num_images"]


def test_ids_are_the_documented_hex_form():
    for rel in (TRAIN, VAL):
        ids = _ids(rel)
        assert all(isinstance(i, str) and len(i) == 16 for i in ids), f"{rel} 的 id 不是 16 字元的字串"


def test_seaclear_index_line_count_matches_manifest():
    lines = (REPO_ROOT / SEACLEAR_INDEX).read_text(encoding="utf-8").splitlines()
    assert len(lines) == len(set(lines)) == 8610, "SeaClear 索引應是 8,610 筆且不重複"
    man = load_json("data/MANIFEST.json")
    sc = next(d for d in man["datasets"] if "SeaClear" in d["name"])
    assert sc["counts"]["indexed_images"] == len(lines)


def test_no_machine_absolute_paths_in_split_files():
    """切分檔裡只能有 id 或倉內相對路徑，不能殘留當時那台機器的絕對路徑。

    需要檢查的樣本以串接組成，否則本檔會先被 repo_hygiene 的絕對路徑規則擋下。
    """
    needles = (":\\", ":/", "/U" + "sers/", "/h" + "ome/", "/mn" + "t/")
    for rel in (TRAIN, VAL, SEACLEAR_INDEX):
        text = (REPO_ROOT / rel).read_text(encoding="utf-8")
        for needle in needles:
            assert needle not in text, f"{rel} 含機器絕對路徑 {needle!r}"


def test_split_files_match_manifest_bytes_and_sha():
    man = load_json("data/MANIFEST.json")
    by_path = {e["path"]: e for e in man["shipped_config_files"]}
    for rel in (TRAIN, VAL, SEACLEAR_INDEX):
        entry = by_path[rel]
        p = REPO_ROOT / rel
        assert sha256_of(p) == entry["sha256"], f"{rel} SHA256 與 MANIFEST 不符"
        assert p.stat().st_size == entry["bytes"], f"{rel} 位元組數與 MANIFEST 不符"
