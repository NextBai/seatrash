"""評估口徑契約：34 類 macro mAP@0.5 的定義不可被無聲改動。

主辦方確認的計分口徑只有這一種（見 docs/results.md §1 與 docs/ENSEMBLE.md）。
`params.iouThrs` / `maxDets` / `catIds` 任何一項變動都會讓數字與競賽分數不可比，
所以把它們釘在這裡。
"""
from __future__ import annotations

import re

from _contract import REPO_ROOT, module_constants, read_text

EVAL = "eval_map50.py"
#: 需要做子集評估的兩支腳本（U1 修復的落點）
SUBSET_EVALS = (
    "ensemble/scripts/eval_letterbox_dfine.py",
    "ensemble/scripts/optimized_inference.py",
)


def test_target_categories_are_0_to_33():
    assert module_constants(EVAL)["TARGET_CAT_IDS"] == list(range(34))


def test_cocoeval_parameters_are_pinned():
    src = read_text(EVAL)
    assert re.search(r"ev\.params\.iouThrs\s*=\s*\[0\.5\]", src), "IoU 門檻必須是 0.5 單點"
    assert re.search(r"ev\.params\.maxDets\s*=\s*\[1,\s*10,\s*100\]", src), "maxDets 要與 COCO 慣例一致"
    assert re.search(r"ev\.params\.catIds\s*=\s*cat_ids", src), "catIds 要來自參數而非寫死"
    assert "np.nanmean(ap50)" in src, "macro 的定義是逐類 AP50 取平均（忽略 nan）"


def test_subset_evaluation_restricts_imgids():
    """U1：COCOeval 沒設 `params.imgIds` 時，子集評估被 GT 全集稀釋到 mAP ≈ 0.03。

    這條不是風格要求——它鎖的是一個實際花掉半天排查的錯誤。任何一支評估腳本
    失去該指派，測試就會紅。
    """
    for rel in SUBSET_EVALS:
        src = read_text(rel)
        assert re.search(r"params\.imgIds\s*=", src), f"{rel} 失去 U1 的 imgIds 指派"
    assert (REPO_ROOT / EVAL).exists()


def test_seed_is_pinned_in_eval():
    assert module_constants(EVAL)["SEED"] == 42


def test_eval_uses_pycocotools_not_a_homegrown_iou():
    src = read_text(EVAL)
    assert "from pycocotools.coco import COCO" in src
    assert "from pycocotools.cocoeval import COCOeval" in src


def test_self_consistency_harness_exists():
    """eval_map50 內建的自我檢驗（GT 自比對 = 1.0）是這支腳本可信度的來源。"""
    src = read_text(EVAL)
    assert "def run_self_consistency_test" in src
