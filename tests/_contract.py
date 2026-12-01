"""測試用的唯讀工具：以 AST 取模組常數、算雜湊、載入 JSON。

這裡的函式刻意不 import 任何被測腳本，因為那些腳本在模組層 import torch /
pycocotools，一 import 就需要 GPU 環境。AST 解析只讀文字，因此在純粹的
Python 3.12（CI 的 ubuntu-latest）也能跑。
"""
from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

#: 表達式太複雜（Path 拼接、torch.device(...)）時放進字典的記號。
UNPARSED = "<<unparsed>>"


def _fold(value: ast.expr):
    """盡力把一個表達式折成 Python 值；折不動就回 UNPARSED。"""
    try:
        return ast.literal_eval(value)
    except Exception:
        pass
    # list(range(34)) / list(range(0, 34)) —— TARGET_CAT_IDS 就是這種寫法
    if (
        isinstance(value, ast.Call)
        and isinstance(value.func, ast.Name)
        and value.func.id == "list"
        and value.args
    ):
        inner = value.args[0]
        if isinstance(inner, ast.Call) and isinstance(inner.func, ast.Name) and inner.func.id == "range":
            try:
                return list(range(*[ast.literal_eval(a) for a in inner.args]))
            except Exception:
                return UNPARSED
    return UNPARSED


def module_constants(rel: str, root: Path | None = None) -> dict:
    """回傳 {大寫模組層常數: 值}；值可能是 UNPARSED。"""
    root = root or REPO_ROOT
    src = (root / rel).read_text(encoding="utf-8")
    out: dict = {}
    for node in ast.parse(src).body:
        if not isinstance(node, ast.Assign):
            continue
        for target in node.targets:
            if isinstance(target, ast.Name) and target.id.isupper():
                out[target.id] = _fold(node.value)
    return out


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_json(rel: str, root: Path | None = None):
    root = root or REPO_ROOT
    return json.loads((root / rel).read_text(encoding="utf-8"))


def read_text(rel: str, root: Path | None = None) -> str:
    root = root or REPO_ROOT
    return (root / rel).read_text(encoding="utf-8")
