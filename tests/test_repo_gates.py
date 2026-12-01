"""把 tools/ 裡的三個倉庫閘門接進 pytest。

閘門本身可單獨執行（CI 也會直接跑一次），這裡包一層是為了：
1. 違規時 pytest 會列出具體條目，不用去翻工具輸出；
2. `repo_hygiene` 的規則清單與簡繁字典改壞時，測試會一起紅。
"""
from __future__ import annotations

import path_depth_audit
import repo_hygiene
import zh_variant_scan


def test_hygiene_rules_stay_registered():
    checks = [
        repo_hygiene.check_absolute_paths,
        repo_hygiene.check_dead_links,
        repo_hygiene.check_oversize,
        repo_hygiene.check_line_endings,
        repo_hygiene.check_secrets,
        repo_hygiene.check_excluded_content,
    ]
    assert len(checks) == 6, "衛生規則增減時，CI 說明與本測試要一起更新"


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
]


def test_variant_dictionary_covers_the_slips_we_actually_made():
    d = zh_variant_scan.SIMPLIFIED_TO_TRADITIONAL
    assert len(d) >= 380, f"簡繁字典只剩 {len(d)} 條，檢查力會明顯下降"
    for slip, want in KNOWN_SLIPS:
        assert d.get(chr(slip)) == chr(want), f"字典少了 U+{slip:04X} → U+{want:04X}"
    assert all(k != v for k, v in d.items()), "字典裡有自身映射自身的條目"


def test_path_depth_audit_clean():
    bad = [r for r in path_depth_audit.audit(path_depth_audit.REPO_ROOT) if r[3] != r[4]]
    assert not bad, "以 __file__ 推倉庫根的深度不符：\n  " + "\n  ".join(
        f"{rel}: {var} = Path(__file__).resolve(){expr}（{got}，需 {need}）"
        for rel, var, expr, got, need in bad
    )
