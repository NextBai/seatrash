#!/usr/bin/env python3
"""repo_hygiene.py — 發布倉庫的衛生閘門（絕對路徑、死連結、體積、行尾、憑證形狀字串）.

為什麼寫成一個工具而不是靠人看
------------------------------
發布樹是從本機工作環境搬出來的，最容易外洩的不是密碼，而是「你本機長什麼樣」：
開頭的磁碟機代號、家目錄、Desktop 路徑、還有改檔時順手留下的 CR。
這些都能用固定規則掃出來，不該留給人工。

七項檢查
--------
1. `absolute_paths`  —— 磁碟機代號、POSIX 家目錄、`Desktop/` 等本機絕對路徑
2. `dead_links`      —— Markdown 相對連結指向不存在的檔
3. `oversize`        —— 單檔超過體積閘值（預設 50 MB，GitHub 硬上限 100 MB）
4. `line_endings`    —— 文字檔殘留 CRLF／單獨 CR（本倉 `.gitattributes` 全倉 LF）
5. `secret_shapes`   —— 長得像憑證的字串（token 前綴、PEM header、Bearer）
6. `excluded_present` —— 發布閘規定不進倉的內容真的出現在樹裡（權重、影像、訓練產物）
7. `agent_files`      —— Coding Agent 設定檔與產物目錄（對外發布一律排除）

`archive/` 只跳過第 4 項與第 6 項的部分規則之外的全部檢查：
歷史快照不翻新內容，但照樣不得洩漏本機路徑與憑證。

用法
----
    python tools/repo_hygiene.py                 # 全部檢查，有違規 exit 1
    python tools/repo_hygiene.py --max-mb 50
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SELF = Path(__file__).resolve()

TEXT_SUFFIXES = {
    ".md", ".json", ".yml", ".yaml", ".txt", ".py", ".cfg", ".ini",
    ".lock", ".toml", ".csv", ".ps1", ".gitignore", ".attributes",
}
SKIP_DIR_PARTS = {".git", "__pycache__", ".venv", "venv"}

# 1) 本機絕對路徑
ABS_WINDOWS = re.compile(r"\b[A-Za-z]:[\\/]{1,2}[^\s\"'`)]")
ABS_POSIX_HOME = re.compile(r"(?<![\w.])/(?:home|Users|mnt|Volumes|private(?:/var)?)/")
ABS_DESKTOP = re.compile(r"(?:^|[\s\"'`(=])Desktop[/\\]")

# 5) 憑證形狀
SECRET_PATTERNS = {
    "github-token": re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{16,}\b"),
    "github-fine-grained": re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"),
    "huggingface-token": re.compile(r"\bhf_[A-Za-z0-9]{20,}\b"),
    "openai-style-key": re.compile(r"\bsk-[A-Za-z0-9]{20,}\b"),
    "slack-token": re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}\b"),
    "aws-access-key": re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    "pem-header": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    "google-api-key": re.compile(r"\bAIza[0-9A-Za-z_\-]{30,}\b"),
}
# 檔名本身就是憑證範本/環境檔，一律不該出現在發布樹
SECRET_FILENAMES = re.compile(
    r"(?:^|/)(?:\.env$|\.env\..+$|credentials[^/]*\.json$|secrets?[^/]*\.(?:json|ya?ml)$|"
    r"service-account[^/]*\.json$|id_(?:rsa|ecdsa|ed25519)$)"
)
# 6) 發布閘排除項
EXCLUDED_PATH_RULES = {
    "weights": re.compile(r"^.*\.(?:pth|pt|ckpt|safetensors|onnx|tflite|h5)$"),
    "training-output": re.compile(r"^(?:runs|wandb)/"),
    "inference-cache": re.compile(r"^ensemble/outputs/"),
    "dataset-dir": re.compile(r"^(?:data|Data)/(?!(?:MANIFEST\.json|README\.md)$)"),
    "research-data": re.compile(r"^research/(?:data|checkpoints|weights)/"),
    "image-asset": re.compile(r"^.*\.(?:jpg|jpeg|png|bmp|tif|tiff|webm|mp4)$"),
}

# 允許的例外：檔案本身說明這些規則時會提到模式字串
ALLOWED_ABS_HITS: set[str] = set()


def _rel(p: Path, root: Path) -> str:
    return p.relative_to(root).as_posix()


def iter_text_files(root: Path = REPO_ROOT) -> list[Path]:
    out: list[Path] = []
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        parts = p.relative_to(root).parts
        if SKIP_DIR_PARTS & set(parts):
            continue
        if p.resolve() == SELF:  # 本檔內含檢查用的正規字樣板
            continue
        suf = p.suffix.lower()
        if suf in TEXT_SUFFIXES or p.name in {".gitignore", ".gitattributes", "LICENSE"}:
            out.append(p)
    return out


def check_absolute_paths(root: Path = REPO_ROOT) -> list[str]:
    findings = []
    for p in iter_text_files(root):
        rel = _rel(p, root)
        for i, line in enumerate(p.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
            if f"{rel}:{i}" in ALLOWED_ABS_HITS:
                continue
            for name, rx in (("windows-drive", ABS_WINDOWS),
                             ("posix-home", ABS_POSIX_HOME),
                             ("desktop-path", ABS_DESKTOP)):
                if rx.search(line):
                    findings.append(f"[absolute_paths] {rel}:{i} {name}: {line.strip()[:90]}")
    return findings


def check_dead_links(root: Path = REPO_ROOT) -> list[str]:
    rx = re.compile(r"\[[^\]]*\]\(([^)\s]+)\)")
    findings = []
    for p in sorted(root.rglob("*.md")):
        rel = _rel(p, root)
        for i, line in enumerate(p.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
            for m in rx.finditer(line):
                target = m.group(1)
                if target.startswith(("http://", "https://", "#", "mailto:")):
                    continue
                path_part = target.split("#")[0]
                if not path_part:
                    continue
                if not (p.parent / path_part).resolve().exists():
                    findings.append(f"[dead_links] {rel}:{i} -> {target}")
    return findings


def check_oversize(root: Path = REPO_ROOT, max_mb: float = 50.0) -> list[str]:
    limit = int(max_mb * 1024 * 1024)
    findings = []
    for p in sorted(root.rglob("*")):
        if not p.is_file() or (SKIP_DIR_PARTS & set(p.relative_to(root).parts)):
            continue
        size = p.stat().st_size
        if size > limit:
            findings.append(f"[oversize] {_rel(p, root)} = {size / 1e6:.1f} MB")
    return findings


def check_line_endings(root: Path = REPO_ROOT) -> list[str]:
    findings = []
    for p in iter_text_files(root):
        if _rel(p, root).startswith("archive/"):
            continue
        raw = p.read_bytes()
        if b"\r\n" in raw:
            findings.append(f"[line_endings] {_rel(p, root)} 含 CRLF")
        elif b"\r" in raw:
            findings.append(f"[line_endings] {_rel(p, root)} 含單獨 CR")
    return findings


def check_secrets(root: Path = REPO_ROOT) -> list[str]:
    findings = []
    for p in iter_text_files(root):
        rel = _rel(p, root)
        if SECRET_FILENAMES.search("/" + rel):
            findings.append(f"[secret_shapes] {rel} 檔名屬於憑證／環境檔")
            continue
        for i, line in enumerate(p.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
            for name, rx in SECRET_PATTERNS.items():
                if rx.search(line):
                    findings.append(f"[secret_shapes] {rel}:{i} {name}（內容已省略）")
    return findings


def check_excluded_content(root: Path = REPO_ROOT) -> list[str]:
    findings = []
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        parts = p.relative_to(root).parts
        if SKIP_DIR_PARTS & set(parts):
            continue
        rel = _rel(p, root)
        for name, rx in EXCLUDED_PATH_RULES.items():
            if rx.search(rel):
                findings.append(f"[excluded_present] {rel} 匹配發布閘排除規則「{name}」")
                break
    return findings


# 7) Coding Agent 設定檔與產物
#    這類檔記錄的是「用哪個代理、把工作怎麼丟給代理」，不是研究成果本身。
#    一旦進公開倉，讀者看到的工作流程與實際狀況不符，而且要清就得改寫歷史
#    ＋force-push（已合併 PR 的 refs/pull/N/head 仍在服務端留一份物件），
#    成本與收益完全不對稱。所以規則放在最外層：路徑出現即違規，不看內容。
AGENT_DIR_NAMES = {
    ".claude", ".qoder", ".cursor", ".windsurf", ".aider", ".continue",
    ".augment", ".kiro", ".zed", ".opencode", ".codex", ".superpowers",
}
AGENT_DIR_PATHS = {"docs/superpowers"}
AGENT_FILE_NAMES = {
    "CLAUDE.md", "AGENTS.md", "GEMINI.md", "QODER.md", "CURSOR.md",
    ".cursorrules", ".windsurfrules", ".clinerules", ".aider.conf.yml",
    ".mcp.json", "copilot-instructions.md",
}


def check_agent_files(root: Path = REPO_ROOT) -> list[str]:
    """發布樹裡不得出現任何 Coding Agent 設定檔或代理產物目錄。"""
    findings = []
    for p in sorted(root.rglob("*")):
        rel = _rel(p, root)
        parts = rel.split("/")
        if SKIP_DIR_PARTS & set(parts):
            continue
        if AGENT_DIR_NAMES & set(parts):
            findings.append(f"[agent_files] {rel} 位於 Coding Agent 目錄")
        elif "/".join(parts[:2]) in AGENT_DIR_PATHS:
            findings.append(f"[agent_files] {rel} 屬於代理產物路徑")
        elif p.name in AGENT_FILE_NAMES:
            findings.append(f"[agent_files] {rel} 是 Coding Agent 設定檔")
    return findings


def run_all(root: Path = REPO_ROOT, max_mb: float = 50.0) -> list[str]:
    return (
        check_absolute_paths(root)
        + check_dead_links(root)
        + check_oversize(root, max_mb)
        + check_line_endings(root)
        + check_secrets(root)
        + check_excluded_content(root)
        + check_agent_files(root)
    )


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="SeaTrash 發布倉庫衛生檢查")
    ap.add_argument("--root", default=str(REPO_ROOT))
    ap.add_argument("--max-mb", type=float, default=50.0)
    args = ap.parse_args(argv)
    root = Path(args.root).resolve()
    if not root.is_dir():
        print(f"[FATAL] 根目錄不存在：{root}", file=sys.stderr)
        return 2
    findings = run_all(root, args.max_mb)
    if findings:
        for f in findings:
            print(f)
        print(f"--- 衛生檢查違規 {len(findings)} 項 ---")
        return 1
    print(f"--- 檢查 {len(iter_text_files(root))} 個文字檔，7 項衛生規則全過 ---")
    print("[OK] repo_hygiene")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
