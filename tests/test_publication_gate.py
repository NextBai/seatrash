"""發布閘：AI 協作內部檔不得被當成倉庫內容引用。

原專案有放在 AI 代理人內部目錄的設計規格檔。依發布政策這類檔留在本機，
所以倉裡只允許一種提及方式——明確標註「未隨倉附上／非公開素材」的說明句。
本檔鎖的就是這條界線：把它寫成連結、或寫成「請見倉內某檔」，都會紅。

注意清單用串接寫法：避免這個檔案自身被自己定義的規則命中。
"""
from __future__ import annotations

import re

import repo_hygiene

ALLOW_MARKERS = ("未隨倉附上", "非公開素材", "未納入發布樹", "不在倉內", "未隨倉")
INTERNAL_PATTERNS = (
    "." + "cla" + "ude",
    "CLA" + "UDE.md",
    "cursor" + "rules",
    "." + "aide" + "r",
    "GEM" + "INI.md",
    "." + "qod" + "er",
)


def test_no_internal_file_is_linked_as_repo_content():
    bad = []
    for p in repo_hygiene.iter_text_files(repo_hygiene.REPO_ROOT):
        rel = p.relative_to(repo_hygiene.REPO_ROOT).as_posix()
        for lineno, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            for needle in INTERNAL_PATTERNS:
                if needle.lower() not in line.lower():
                    continue
                if re.search(r"\]\([^)]*" + re.escape(needle), line, re.I):
                    bad.append(f"{rel}:{lineno} 把 {needle} 寫成連結")
                elif not any(m in line for m in ALLOW_MARKERS):
                    bad.append(f"{rel}:{lineno} 提及 {needle} 但未標註它未隨倉附上")
    assert not bad, "內部素材引用方式不符發布閘：\n  " + "\n  ".join(bad)


def test_excluded_content_gate_has_no_hits():
    """發布樹應該只有文字與小體積圖檔；這條把「體積與內容掃描」變成常駐檢查。"""
    assert repo_hygiene.check_excluded_content(repo_hygiene.REPO_ROOT) == []
