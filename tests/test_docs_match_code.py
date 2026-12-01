"""文件與程式碼的數字一致性：公開口號級的數字必須等於程式碼常數。

本倉 README 的兩個headline（F3 閘門 0.7659、F4 提交 0.7416315）來自實測，
寫進程式碼當閘門。文件改一個字、程式碼改一個小數，讀者就會拿到對不上的東西，
所以這條測試把兩邊釘在一起。
"""
from __future__ import annotations

from _contract import load_json, module_constants, read_text

GATE = "0.7659"
SUBMIT_SCORE = "0.7416315"
F4_SHA = "ff8587d7650a62ff9b98fc3539a776d3feba3c1ca993adb80ff05e94eceffe58"

#: 中英兩份 README 都要出現的頭條數字（雙語對稱的最小要求）
BILINGUAL_HEADLINE = [GATE, SUBMIT_SCORE, "2:2:1", "1,512"]


def test_gate_target_equals_documented_number():
    assert str(module_constants("ensemble/scripts/optimized_inference.py")["GATE_TARGET"]) == GATE


def test_both_readmes_carry_the_same_headline_numbers():
    for rel in ("README.md", "README.en.md"):
        text = read_text(rel)
        for token in BILINGUAL_HEADLINE:
            assert token in text, f"{rel} 少了 {token}——中英版不一致"


def test_submission_score_appears_in_weight_and_inference_docs():
    for rel in ("docs/results.md", "docs/ENSEMBLE.md", "docs/INFER.md", "models/README.md"):
        assert SUBMIT_SCORE in read_text(rel), f"{rel} 未記錄 F4 提交分數"
    assert SUBMIT_SCORE in read_text("ensemble/scripts/optimized_inference.py")


def test_f4_anchor_sha_in_docs_equals_code_constant():
    code = module_constants("ensemble/scripts/optimized_inference.py")["F4_ANCHOR_SHA256"]
    assert code == F4_SHA
    for rel in ("docs/results.md", "docs/ENSEMBLE.md", "docs/INFER.md"):
        assert F4_SHA in read_text(rel), f"{rel} 的 F4 錨點缺失或不同版"


def test_h1_delta_section_has_both_measures():
    """H1 的兩個 Δ（全量點估計 +0.0091 與 bootstrap 平均 +0.0068）都要在場。

    只留一個就會讓人以為另一個是筆誤；這是 docs/results.md §3 那節存在的理由。
    """
    text = read_text("docs/results.md")
    for token in ("0.7568", "+0.0091", "0.0068", "+0.0019", "+0.0122", "0.9950", "20260820"):
        assert token in text, f"docs/results.md 少了 H1 復算需要的 {token}"


def test_weights_bytes_in_manifest_match_attribution_doc():
    man = load_json("data/MANIFEST.json")
    doc = read_text("docs/LICENSE_AND_ATTRIBUTION.md")
    for w in man["project_weights_not_shipped_here"]:
        assert f"{w['bytes']:,}" in doc, f"{w['name']} 的位元組數在授權文件中對不上"


DFINE_COMMIT = "267a6da6d04c8ad52e54120692896515b9e55981"
ECDET_COMMIT = "5085388d212e904af063e82124bd62cf6ba2f809"
#: 上游 commit 被提到的地方——縮寫版會讓人在自己的 clone 上找不到該 commit
COMMIT_DOCS = (
    "README.md",
    "README.en.md",
    "configs/README.md",
    "docs/reproduction.md",
    "docs/SOURCES.md",
    "docs/LICENSE_AND_ATTRIBUTION.md",
)


def test_upstream_commits_are_written_in_full_everywhere():
    for rel in COMMIT_DOCS:
        text = read_text(rel)
        for sha in (DFINE_COMMIT, ECDET_COMMIT):
            assert sha in text, f"{rel} 的 D-FINE／EdgeCrafter commit 不是完整的 40 字元"
