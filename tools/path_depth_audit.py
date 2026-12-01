#!/usr/bin/env python3
"""path_depth_audit.py — 審計「用 __file__ 推倉庫根」的寫法是否與檔案實際深度一致.

規則
----
設 D = 檔案相對於倉庫根的目錄層數（`infer_submit.py` 的 D=0、
`ensemble/scripts/x.py` 的 D=2）：

* `X_ROOT = Path(__file__).resolve().parent×n` → n 必須等於 D + 1
* `X_ROOT = Path(__file__).resolve().parents[k]` → k 必須等於 D

只審計賦值給名稱含 ROOT／BASE_DIR 變數的行；取得「腳本自身目錄」的用法
（例如同目錄 relative import）不在範圍，因為那與倉庫根深度無關。

為什麼要這個閘門
----------------
off-by-one 在這裡是靜默失敗：路徑拼錯時不會報錯，只會在錯誤的位置建目錄、
讀不到權重時才間接爆。發布前用這個檢查抓到 2 處。

用法
----
    python tools/path_depth_audit.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

PARENT_DOT = re.compile(
    r"^(\w*(?:ROOT|BASE_DIR))\s*=\s*Path\(__file__\)\.resolve\(\)((?:\.parent(?!\w))+)", re.M
)
PARENTS_IDX = re.compile(
    r"^(\w*(?:ROOT|BASE_DIR))\s*=\s*Path\(__file__\)\.resolve\(\)\.parents\[(\d+)\]", re.M
)
SELF = Path(__file__).resolve()


def audit(root: Path = REPO_ROOT) -> list[tuple[str, str, str, int, int]]:
    rows: list[tuple[str, str, str, int, int]] = []
    for py in sorted(root.rglob("*.py")):
        rel_parts = py.relative_to(root).parts
        if "archive" in rel_parts or "__pycache__" in rel_parts:
            continue
        if py.resolve() == SELF:
            continue
        depth = len(rel_parts) - 1  # D
        text = py.read_text(encoding="utf-8")
        for m in PARENT_DOT.finditer(text):
            expr = m.group(2)  # (\.parent)+ 只能靠完整重複群取長度
            rows.append((py.as_posix(), m.group(1), expr, len(expr) // 7, depth + 1))
        for m in PARENTS_IDX.finditer(text):
            rows.append((py.as_posix(), m.group(1), f"parents[{m.group(2)}]",
                         int(m.group(2)), depth))
    return rows


def main() -> int:
    rows = audit()
    bad = [r for r in rows if r[3] != r[4]]
    print(f"--- ROOT 類深度表達式 {len(rows)} 處，不符 {len(bad)} 處 ---")
    for rel, var, expr, got, need in bad:
        print(f"[BAD] {rel}: {var} = Path(__file__).resolve(){expr}（得到 {got}，需 {need}）")
    if bad:
        return 1
    print("（全部相符）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
