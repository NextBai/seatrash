"""把 tools/ 裡的三個倉庫閘門接進 pytest。

閘門本身可單獨執行（CI 也會直接跑一次），這裡包一層是為了：
1. 違規時 pytest 會列出具體條目，不用去翻工具輸出；
2. `repo_hygiene` 的規則清單與簡繁字典改壞時，測試會一起紅。
"""
from __future__ import annotations

import inspect

import path_depth_audit
import repo_hygiene
import zh_variant_scan

#: 衛生閘目前應有的七項檢查。增減規則時這個清單、CI 說明與本檔都要一起改。
CHECKS = [
    repo_hygiene.check_absolute_paths,
    repo_hygiene.check_dead_links,
    repo_hygiene.check_oversize,
    repo_hygiene.check_line_endings,
    repo_hygiene.check_secrets,
    repo_hygiene.check_excluded_content,
    repo_hygiene.check_agent_files,
]


def test_hygiene_rules_stay_registered():
    assert len(CHECKS) == 7, "衛生規則增減時，CI 說明與本測試要一起更新"


def test_hygiene_rules_are_wired_into_run_all():
    """規則掛在清單上卻沒接進 `run_all()`，CI 就靜默地不再擋它。

    `test_no_hygiene_findings` 只跑 run_all 的實際輸出，所以漏接的那一項永遠
    不會紅。這裡直接讀 `run_all` 的來源，確認每一項都真的接了進去。
    """
    src = inspect.getsource(repo_hygiene.run_all)
    missing = [f.__name__ for f in CHECKS if f.__name__ not in src]
    assert not missing, "run_all() 沒把這些檢查排進去，CI 不會擋：\n  " + "\n  ".join(missing)


def test_no_hygiene_findings():
    findings = repo_hygiene.run_all(repo_hygiene.REPO_ROOT)
    assert not findings, "倉庫衛生違規：\n  " + "\n  ".join(findings)


def test_no_simplified_glyphs():
    hits = []
    root = zh_variant_scan.REPO_ROOT
    for p in zh_variant_scan.iter_targets([root]):
        for lineno, glyphs, line in zh_variant_scan.scan_file(p):
            rel = p.relative_to(root).as_posix()
            hits.append(f"{rel}:{lineno} {'/'.join(glyphs)} — {line.strip()[:60]}")
    assert not hits, "簡體字形殘留：\n  " + "\n  ".join(hits)


#: 本輪撰寫過程中實際打錯過的字（簡體／日式異體 → 繁體正字）的碼位對。
#: 用碼位寫是為了讓本檔自身也能通過簡繁檢查。
KNOWN_SLIPS = [
    (0x68C0, 0x6AA2),
    (0x72EC, 0x7368),
    (0x4E49, 0x7FA9),
    (0x522B, 0x5225),
    (0x4E24, 0x5169),
    (0x7B80, 0x7C21),
    (0x53D1, 0x767C),
    (0x73B0, 0x73FE),
    # 第二批：用 OpenCC s2t 對全倉逐字 diff 才抓出來的漏網字形（只收單一碼位對單一正字者）
    (0x8BAD, 0x8A13),
    (0x7EC3, 0x7DF4),
    (0x8BEF, 0x8AA4),
    (0x6CA1, 0x6C92),
    (0x62A0, 0x6473),
    (0x998F, 0x993E),
    # 第三批：拿本倉字典去掃四棵兄弟發布樹才暴露出來的缺口（字典缺這些碼位時，
    # 隔壁倉的同類滑字連本倉的閘門也擋不住）。
    (0x51CF, 0x6E1B),
    (0x5219, 0x5247),
    (0x7EA6, 0x7D04),
    (0x9608, 0x95BE),
    (0x626B, 0x6383),
    (0x4FA5, 0x50E5),
    (0x9971, 0x98FD),
    (0x8BE5, 0x8A72),
    (0x4ED3, 0x5009),
]


def test_variant_dictionary_covers_the_slips_we_actually_made():
    d = zh_variant_scan.SIMPLIFIED_TO_TRADITIONAL
    assert len(d) >= 380, f"簡繁字典只剩 {len(d)} 條，檢查力會明顯下降"
    for slip, want in KNOWN_SLIPS:
        assert d.get(chr(slip)) == chr(want), f"字典少了 U+{slip:04X} → U+{want:04X}"
    assert all(k != v for k, v in d.items()), "字典裡有自身映射自身的條目"
    assert "占" not in d, "占＝占卜是繁體正字，收進字典會誤判合法用法"


def test_path_depth_audit_clean():
    bad = [r for r in path_depth_audit.audit(path_depth_audit.REPO_ROOT) if r[3] != r[4]]
    assert not bad, "以 __file__ 推倉庫根的深度不符：\n  " + "\n  ".join(
        f"{rel}: {var} = Path(__file__).resolve(){expr}（{got}，需 {need}）"
        for rel, var, expr, got, need in bad
    )


def test_hygiene_catches_absolute_path(tmp_path):
    path = "C:" + "\\" + "Users" + "\\" + "alice" + "\\" + "project" + "\\" + "data.csv"
    (tmp_path / "notes.md").write_text(f"local file: {path}\n", encoding="utf-8")
    findings = repo_hygiene.check_absolute_paths(tmp_path)
    assert findings and "windows-drive" in findings[0]


def test_hygiene_catches_secret_shape(tmp_path):
    token = "ghp_" + "a" * 24
    (tmp_path / "notes.md").write_text(f"token: {token}\n", encoding="utf-8")
    findings = repo_hygiene.check_secrets(tmp_path)
    assert findings and "github-token" in findings[0]


def test_hygiene_catches_crlf(tmp_path):
    (tmp_path / "notes.md").write_bytes(b"line one\r\nline two\r\n")
    findings = repo_hygiene.check_line_endings(tmp_path)
    assert findings and "CRLF" in findings[0]


def test_hygiene_catches_agent_file(tmp_path):
    agent_name = "CLAUDE" + ".md"
    (tmp_path / agent_name).write_text("agent notes\n", encoding="utf-8")
    findings = repo_hygiene.check_agent_files(tmp_path)
    assert findings and "Coding Agent" in findings[0]


def test_hygiene_catches_excluded_weight_file(tmp_path):
    (tmp_path / "model.pth").write_bytes(b"weights")
    findings = repo_hygiene.check_excluded_content(tmp_path)
    assert findings and "weights" in findings[0]
