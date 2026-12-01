# archive/ — 失敗線

LIVE 不依賴本目錄。

| 目錄 | 內容 | 隨倉附上 |
|------|------|----------|
| `night_push/scripts/` | 2026-08-31 夜間衝分腳本（8 支） | 是（腳本）；CSV 產物否 |
| `dead_scripts/` | SAHI／TTA／診斷、舊 ensemble core、wbf 掃描（31 支） | 是（腳本）；預測 dump 否 |
| `failed_weights/` | H4／G4／Z3 多餘 ckpt、重複 best／last | 否——權重不進 Git |
| `ensemble_outputs/` | 非 F3／F4 的實驗產物、H1 700 MB dump | 否——體積 |
| `logs/`、`training/` | 舊訓練／推論 log、tensorboard、probe1 輸出 | 否——體積與無重現價值 |
| `docs/` | 過期設計、完整 ENSEMBLE 流水帳、NIGHT_PUSH 紀錄 | 否——結論已整理進 `../docs/` |

本目錄實際隨倉 39 支 .py + 本 README（實測 499 KB）；上表下半部是原專案確實存在、
但依發布閘刻意不附上的內容，列出是為了說明「失敗線有跡可尋，只是不在 Git 裡」。

T3 訓練輸出預設在 `<repo>/runs/dfine_letterbox/`（可用環境變數 `SEATRASH_RUNS` 覆寫；訓練產物不隨倉附上）。

## 隨附程度

本目錄是**決策證據快照**，不是可執行套件：

- `dead_scripts/`、`night_push/scripts/` 保留當時寫法（含已擱置的 SAHI／TTA 實驗），
  其中兩支腳本在原專案就未取得完整匯入（`sahi_pkg/sahi_skeleton.py` 的 `Image`／`sys`、
  `wbf_sweeps/p5_sahi_240.py` 的 `WBF_SKIP_BOX_THR`，後者有 `in dir()` 防護），
  我們刻意不回頭修，避免讓擱置實驗看起來像跑得動的程式。
- 這些腳本多數把 `external/D-FINE`、`external/EdgeCrafter` 加進 `sys.path`；上游原始碼
  不隨倉附上，需依 `docs/reproduction.md` 自行 clone 後才能還原執行環境。
- 訓練權重、預測 dump、log、tensorboard 皆未隨附（體積與可重現性考量）。
