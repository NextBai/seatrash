# research/ — v6.1 探針與資料契約

**不進提交。** 探針未過 Δ mAP 門檻，不得改 `infer_submit.py` 或 LIVE 權重。

## 內容

| 路徑 | 角色 |
|------|------|
| `scripts/` | Phase 0、探針 #1、Dense CP、SAM2、Z3 |
| `data/` | MDImageNet 原圖、unified JSON、SeaClear/TACO、Dense CP bank、splits_coco |
| `checkpoints/sam2_hiera_large/` | SAM2 離線 mask |
| `configs/class_mapping.json` | Phase 0 對映 |
| `ABLATION.md` | 探針紀錄 |
| `docs/PHASE0_REPORT.md`（倉庫根視角：`research/docs/PHASE0_REPORT.md`） | Phase 0 結案 |

本表路徑以 `research/` 為基準。其中 `data/` 與 `checkpoints/` 兩列是原工作環境的實際位置，
**不進 Git**（`.gitignore` 的 `/research/data/`、`/research/checkpoints/`）；數量與 SHA256 見
[`../data/MANIFEST.json`](../data/MANIFEST.json)，重建順序見 [`../docs/reproduction.md`](../docs/reproduction.md) §4。

LIVE 推論只讀 `data/splits/val.json` + `data/splits/images/val/`。
T3 訓練讀 `data/splits/images/train` + `train_dcp.json`。
