"""對外 URL 白名單：倉裡每個 Markdown 的 GitHub／Hugging Face 連結，只能落在自己的
repo／model／Space，或明確列出的上游資產。

擋的是三種發布時最難用眼睛抓出來的錯誤：

1. **namespace 漂移**——把連結寫成 `huggingface.co/NextBai/...`（模型與 Space 的
   帳號其實是 `LawrenceBai`），或從別案的 README 複製貼上後殘留的 repo 名。
2. **幽靈資源**——還沒建立的 model repo 或 Space 不會在 push 時報錯，只會在讀者
   點下去時給 404；白名單逼每個新名稱都經過人的判斷。
3. **上游不可追溯**——外部模型與權重來源必須逐條列在這裡，而不是隨手貼連結。

這一檔刻意不連網：CI 不依賴外部可用性，也不讓網路波動變成紅燈。它保證的是「倉裡
宣稱的網址，正好是我們打算讓讀者看到的那幾條」。要新增合法連結，就把它的確切
prefix 加進 ALLOW_PREFIXES，並在 commit 訊息說明那是什麼。
"""
from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

URL_RX = re.compile(r"https://(?:github\.com|huggingface\.co)/[\w./-]+")

SKIP_DIR_PARTS = {".git", "node_modules", "__pycache__", ".pytest_cache"}

# 自有資產（repo／model／Space）與本倉實際引用的上游，逐條列明。
ALLOW_PREFIXES = (
    "https://github.com/NextBai/seatrash-marine-debris",  # 本倉，含 CI badge
    "https://huggingface.co/LawrenceBai/seatrash-marine-debris",  # 權重倉
    "https://huggingface.co/spaces/LawrenceBai/seatrash-results",  # 靜態結果板
    "https://github.com/Peterande/D-FINE",  # 上游偵測器
    "https://github.com/Peterande/storage",  # D-FINE 預訓練權重的 release 檔
    "https://github.com/Intellindust-AI-Lab/EdgeCrafter",  # 上游邊緣蒸餾工具
    "https://huggingface.co/facebook/sam2.1-hiera-large",  # 上游分割模型
)

_BOUNDARY = "/#:?"


def _doc_paths() -> list[Path]:
    out: list[Path] = []
    for p in sorted(REPO_ROOT.rglob("*.md")):
        if SKIP_DIR_PARTS.intersection(p.parts):
            continue
        out.append(p)
    return out


def _allowed(url: str) -> bool:
    for prefix in ALLOW_PREFIXES:
        if url == prefix or url.startswith(prefix + ".git"):
            return True
        if url.startswith(prefix) and url[len(prefix)] in _BOUNDARY:
            return True
    return False


def test_repo_urls_stay_inside_the_allowlist() -> None:
    offenders: list[str] = []
    seen: set[str] = set()
    for path in _doc_paths():
        text = path.read_bytes().decode("utf-8", errors="replace")
        for url in URL_RX.findall(text):
            seen.add(url)
            if not _allowed(url):
                rel = path.relative_to(REPO_ROOT).as_posix()
                offenders.append(rel + ": " + url)
    detail = "\n".join(sorted(set(offenders)))
    assert not offenders, "文件出現白名單外的 GitHub／Hugging Face 連結：\n" + detail
    assert seen, "倉裡沒有任何 GitHub／Hugging Face 連結，白名單可能已過期"
