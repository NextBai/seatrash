"""pytest 共用設定：把倉庫根與 tests/ 自身加進 sys.path。

本倉的測試**只需要標準庫**——它們審計的是程式碼與文件的一致性，不是模型效能。
因此 `infer_submit.py`、`optimized_inference.py` 這類會 import torch 的檔案一律用
AST 讀常數（見 `_contract.module_constants`），絕不 exec，否則 CI 就得裝 2 GB 的
CUDA 栧才能跑幾個字串比對。
"""
from __future__ import annotations

import sys
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parent

for p in (REPO_ROOT, TESTS_DIR, TESTS_DIR.parent / "tools"):
    s = str(p)
    if s not in sys.path:
        sys.path.insert(0, s)
