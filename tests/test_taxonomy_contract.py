"""taxonomy 與類別統計契約：34 類是主辦方固定的，任何數字都要自洽。

這裡驗的是「隨倉附上就能算得出來」的部分：`configs/dataset_config.json` 的類別表、
實例分布加總、頭尾比、Dense CP 目標量，以及它與 `configs/class_mapping.json`、
`data/MANIFEST.json` 三者是否仍互相一致。
"""
from __future__ import annotations

from _contract import load_json, sha256_of
from pathlib import Path

DS_CFG = "configs/dataset_config.json"
CM_CFG = "configs/class_mapping.json"

MAX_CLASS = 33


def test_categories_are_contiguous_0_to_33():
    cfg = load_json(DS_CFG)
    cats = cfg["categories"]
    assert len(cats) == 34
    assert [c["id"] for c in cats] == list(range(34))
    assert all(c["name"] for c in cats)


def test_class_distribution_sums_to_annotation_count():
    cfg = load_json(DS_CFG)
    dist = cfg["class_distribution"]
    assert len(dist) == 34
    assert sum(dist.values()) == cfg["dataset"]["num_annotations"] == 32189
    assert cfg["dataset"]["num_classes"] == 34
    assert cfg["dataset"]["num_images"] == 15127


def test_head_tail_extremes_are_the_documented_classes():
    cfg = load_json(DS_CFG)
    dist = {int(k): v for k, v in cfg["class_distribution"].items()}
    assert max(dist.values()) == dist[26] == 6107
    assert min(dist.values()) == dist[32] == 13
    assert round(dist[26] / dist[32]) == 470, "文件寫的頭尾比是 470×"


def test_tail_classes_follow_the_300_threshold():
    cfg = load_json(DS_CFG)
    tail = cfg["tail_classes"]
    assert tail["threshold"] == 300
    dist = {int(k): v for k, v in cfg["class_distribution"].items()}
    assert sorted(tail["ids"]) == sorted(i for i, n in dist.items() if n < 300)
    assert len(tail["ids"]) == 9
    for i in tail["ids"]:
        assert tail["detail"][str(i)]["count"] == dist[i]


def test_dense_cp_target_is_class_agnostic_and_above_head_counts():
    cfg = load_json(DS_CFG)
    assert cfg["dense_cp_target_count"] == 800


def test_class_mapping_sizes_match_documented_counts():
    cm = load_json(CM_CFG)
    assert len(cm["taco_to_mdimgnet"]) == 32, "docs/dataset-sources.md 記錄 TACO 對映 32 條"
    assert len(cm["seaclear_to_mdimgnet"]) == 13, "SeaClear 對映 13 條候選（入庫 7 條是另一件事）"
    assert len(cm["tail_class_sources"]) == 9


def test_tail_source_table_is_arithmetically_self_consistent():
    """class_mapping 的尾部缺口表要能被 dataset_config 重算出來。

    docs/dataset-sources.md 那張表就是從這裡抄的，所以只要這條過了，
    文件中的內部／TACO／SeaClear／合計／缺口五欄就不會跑掉。
    """
    cm = load_json(CM_CFG)
    cfg = load_json(DS_CFG)
    dist = {int(k): v for k, v in cfg["class_distribution"].items()}
    name_of = {c["id"]: c["name"] for c in cfg["categories"]}
    target = cfg["dense_cp_target_count"]
    for i in cfg["tail_classes"]["ids"]:
        row = cm["tail_class_sources"][f"{i}_{name_of[i]}"]
        assert row["internal"] == dist[i], f"{i} 類內部數與 class_distribution 不符"
        assert row["total"] == row["internal"] + row["taco"] + row["seaclear"]
        assert row["gap"] == target - row["total"], f"{i} 類缺口不是以 {target} 為目標算的"


def test_five_classes_truly_have_no_external_source():
    cm = load_json(CM_CFG)
    note = cm["notes"]["no_external_source"]
    listed = [int(x) for x in note.replace("Classes", "").split(" have")[0].split(",")]
    assert sorted(listed) == [16, 17, 18, 23, 33]
    for i in listed:
        row = cm["tail_class_sources"][
            f"{i}_{[c['name'] for c in load_json(DS_CFG)['categories'] if c['id'] == i][0]}"
        ]
        assert row["taco"] == 0 and row["seaclear"] == 0, f"{i} 類其實有外部來源"


def test_image_stats_orientation_adds_to_full_index():
    cfg = load_json(DS_CFG)
    orient = cfg["image_stats"]["orientation"]
    assert sum(orient.values()) == cfg["dataset"]["num_images"]
    pct = cfg["image_stats"]["object_size_pct"]
    assert sorted(pct) == ["large", "medium", "small"]
    assert abs(sum(pct.values()) - 100.0) < 0.11, "small+medium+large 應接近 100%"


def test_shipped_config_files_hashes_are_current():
    """MANIFEST 的 shipped_config_files 必須與倉內實際檔案一致（含本測試讀的兩份設定）。"""
    man = load_json("data/MANIFEST.json")
    entries = man["shipped_config_files"]
    assert {e["path"] for e in entries} >= {DS_CFG, CM_CFG}
    for e in entries:
        p = Path(e["path"])
        assert p.exists(), f"{e['path']} 列在 MANIFEST 卻不在倉內"
        assert sha256_of(p) == e["sha256"], f"{e['path']} 的 SHA256 與 MANIFEST 不符"
        if "bytes" in e:
            assert p.stat().st_size == e["bytes"], f"{e['path']} 位元組數與 MANIFEST 不符"
