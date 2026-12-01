"""LIVE 推論鏈的契約測試：兩支腳本的融合參數必須仍是同一套。

`infer_submit.py`（提交用）與 `ensemble/scripts/optimized_inference.py`（F3/F4 閘門）
是同一套 3 源 WBF 的兩個實作點。歷史上它們走岔過一次，之後靠人工比對收回來，
本檔把那個比對固化成測試：改一邊忘另一邊，這裡就會紅。
"""
from __future__ import annotations

from _contract import module_constants

SUBMIT = "infer_submit.py"
OPTIMIZED = "ensemble/scripts/optimized_inference.py"

#: 兩邊共用的融合參數（名稱不同者另行處理，見 test_max_dets_alias）
SHARED = {
    "INFER_SIZE": 960,
    "NMS_IOU": 0.85,
    "WBF_IOU_THR": 0.85,
    "WBF_SKIP_BOX_THR": 0.001,
    "WBF_CONF_TYPE": "avg",
    "WBF_WEIGHTS": [2.0, 2.0, 1.0],
}


def test_both_scripts_agree_on_fusion_constants():
    a = module_constants(SUBMIT)
    b = module_constants(OPTIMIZED)
    for name, want in SHARED.items():
        assert a.get(name) == want, f"{SUBMIT} 的 {name} 不是 {want}（實得 {a.get(name)!r}）"
        assert b.get(name) == want, f"{OPTIMIZED} 的 {name} 不是 {want}（實得 {b.get(name)!r}）"


def test_max_dets_alias():
    """兩邊用不同變數名表達同一件事：每圖最多 100 個預測。"""
    assert module_constants(SUBMIT)["WBF_MAX_DETS"] == 100
    assert module_constants(OPTIMIZED)["MAX_DETS_PER_IMG"] == 100


def test_gate_anchor_matches_documented_run():
    opt = module_constants(OPTIMIZED)
    assert opt["GATE_TARGET"] == 0.7659, "F3 閘門目標改了，文件與 H1 結論要一起改"
    assert opt["GATE_TOL"] == 0.005
    assert (
        opt["F4_ANCHOR_SHA256"]
        == "ff8587d7650a62ff9b98fc3539a776d3feba3c1ca993adb80ff05e94eceffe58"
    ), "F4 上傳錨點是 0.7416315 那次提交的指紋，改動代表換了產物"


def test_seed_is_pinned():
    assert module_constants(SUBMIT)["SEED"] == 42


def test_three_weight_files_are_the_shipped_names():
    """MANIFEST 列出的三支 LIVE 權重檔名，要對得上腳本硬編碼與 models/README.md。

    權重本身不隨倉附上，所以這條只能驗到「名字與位置對得上」這一層；一旦失配，
    照文件把權重放好之後腳本仍然會找不到檔。
    """
    from pathlib import Path

    from _contract import load_json, read_text

    man = load_json("data/MANIFEST.json")
    entries = man["project_weights_not_shipped_here"]
    assert len(entries) == 3, "LIVE 權重應是 D-FINE-X / ECDet-X / RF-DETR-L 三支"

    for w in entries:
        fn = Path(w["expected_path"]).name
        assert w["bytes"] > 0 and len(w["sha256"]) == 64, f"{fn} 的 MANIFEST 條目不完整"
        for rel in (SUBMIT, OPTIMIZED):
            assert fn in read_text(rel), f"{rel} 沒有引用 LIVE 權重 {fn}"
        assert fn in read_text("models/README.md"), f"models/README.md 少了 {fn} 的下載說明"
