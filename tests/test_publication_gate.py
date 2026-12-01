"""發布閘：AI 協作內部檔不得被當成倉庫內容引用。

原專案有放在 AI 代理人內部目錄的設計規格檔。依發布政策這類檔留在本機，
所以倉裡只允許一種提及方式——明確標註「未隨倉附上／非公開素材」的說明句。
本檔鎖的就是這條界線：把它寫成連結、或寫成「請見倉內某檔」，都會紅。

`.gitignore` 是唯一例外：那裡的檔名全是「這條不入版」的宣告而非引用，而且
gitignore 語法不支援行尾註解（實測把說明接在規則後面會讓該條規則整個失效），
沒有辦法逐行標註。相對地，本檔改用 `git check-ignore` 驗規則確實排得掉路徑。

注意清單用串接寫法：避免這個檔案自身被自己定義的規則命中。
"""
from __future__ import annotations

import re
import shutil
import subprocess

import pytest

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
# .gitignore 應該排掉的 Coding Agent 路徑。會被上面規則命中的檔名同樣用串接寫法。
AGENT_IGNORE_PROBES = (
    "." + "cla" + "ude/PROBE.md",
    "CLA" + "UDE.md",
    "AGENTS.md",
    "GEM" + "INI.md",
    "." + "qod" + "er/settings.json",
    ".cursor/rules.md",
    "." + "cur" + "sor" + "rules",
    ".windsurfrules",
    "." + "aide" + "r.conf.yml",
    ".github/copilot-instructions.md",
    "docs/superpowers/plans/probe.md",
)


def test_no_internal_file_is_linked_as_repo_content():
    bad = []
    for p in repo_hygiene.iter_text_files(repo_hygiene.REPO_ROOT):
        rel = p.relative_to(repo_hygiene.REPO_ROOT).as_posix()
        if rel == ".gitignore":  # 排除規則本身即「未隨倉」的宣告，見模組開頭說明
            continue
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


def test_coding_agent_ignore_rules_take_effect():
    """.gitignore 的代理規則要真的排得掉路徑，不只是字串躺在檔裡。

    gitignore 沒有行尾註解這種語法：把說明文字接在規則後面，該條規則就整個
    失效，而倉庫照樣會收到代理檔。所以這裡不看文字，直接用 `git check-ignore`
    對每個探測路徑做一次功能驗證。工作樹沒有 .git 或找不到 git 時跳過，
    不冒充通過。
    """
    if not (repo_hygiene.REPO_ROOT / ".git").exists():
        pytest.skip("工作樹沒有 .git，無法用 git check-ignore 驗證規則")
    if shutil.which("git") is None:
        pytest.skip("環境找不到 git 執行檔")
    res = subprocess.run(
        ["git", "check-ignore", *AGENT_IGNORE_PROBES],
        cwd=repo_hygiene.REPO_ROOT, capture_output=True, text=True, encoding="utf-8",
    )
    ignored = set(res.stdout.split())
    missing = [p for p in AGENT_IGNORE_PROBES if p not in ignored]
    assert not missing, "以下 Coding Agent 路徑未被 .gitignore 排除：\n  " + "\n  ".join(missing)
