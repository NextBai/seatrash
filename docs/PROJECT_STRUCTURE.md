# 倉庫結構

分層原則只有一條：**看得懂結論的必要條件進 Git，執行期產物一律不進。**

因此同一份專案在三個地方長得不一樣：

| 視角 | 內容 |
|------|------|
| Git（本倉） | 程式碼、設定、切分 id 清單、文件、證據快照 |
| Hugging Face | 三個 LIVE checkpoint（見 `models/README.md`） |
| 本機工作環境 | 資料集、訓練輸出、預測快取、log（全部 gitignore） |

---

## 隨倉附上的內容

```
seatrash-marine-debris/
├── README.md / README.en.md          雙語主文件
├── LICENSE                           Apache-2.0 全文
├── .gitattributes                    全倉 LF、二進位宣告
├── .gitignore                        資料／權重／產物的排除規則
├── requirements.lock                 LIVE 推論鏈依賴 pin
├── pytest.ini                        testpaths = tests
│
├── infer_submit.py                   3 源 WBF 推論（單圖迴圈版）+ S1–S4 預提交檢查
├── eval_map50.py                     macro mAP@0.5 指標實作 + E4 四關自洽性
│
├── ensemble/scripts/                 融合推論鏈
│   ├── optimized_inference.py        LIVE 實作（batch、torch.compile、F4 SHA 防護）
│   ├── eval_letterbox_dfine.py       letterbox 前處理一致性驗證
│   └── smoke_letterbox_loader.py     一個 batch 的可執行斷言
│
├── configs/                          設定與權威切分
│   ├── dataset_config.json           34 類 taxonomy、分布、尾部定義、image_stats
│   ├── class_mapping.json            外部來源 → 34 類對映 + 決策 notes
│   ├── dfine/*.yml                   送進 D-FINE 的訓練設定（3 版）
│   ├── ecdet/*.yml                   送進 EdgeCrafter 的訓練設定（3 版）
│   ├── splits/split_{train,val}.json LIVE 切分 id（13,615 + 1,512）
│   ├── splits/seaclear_image_index.txt
│   └── README.md                     上游目的位置對照表
│
├── data/                             （目錄內容 gitignore，僅這二檔進 Git）
│   ├── MANIFEST.json                 數量／位元組／SHA256／授權／驗證狀態
│   └── README.md                     預期樹形與重建順序
├── scripts/fetch_data.py             --guide / --mkdirs / --weights / --list / --verify-only
├── models/README.md                  HF 倉庫、權重身分、WBF 契約、SAM2 紅線
│
├── research/                         研究支線（探針 #1–15）
│   ├── ABLATION.md                   探針 #1 三臂消融與排查紀錄
│   ├── README.md                     探針索引
│   ├── scripts/                      EDA、Dense CP、增強校準、RF-DETR 重訓、SAM2 mask
│   │   ├── phase1_dense_cp/dense_copy_paste.py
│   │   ├── future_probes/            未上線的訓練腳本（3 支）
│   │   └── README.md
│   └── docs/                         PHASE0_REPORT、PHASE3_DISTILLATION、PHASE4_AF_OTHERS_DESIGN
│
├── archive/                          失敗線快照（39 支 .py + README）
│   ├── night_push/scripts/           2026-08-31 夜間衝分腳本（8 支）
│   └── dead_scripts/                 SAHI／TTA／診斷、舊 ensemble、WBF 掃描（31 支）
│
├── docs/                             技術文件（見下方索引）
├── tools/                            倉庫衛生檢查（繁簡掃描、路徑深度審計、代理檔檢查）
├── tests/                            無 GPU 的一致性測試
└── .github/workflows/ci.yml          pytest + 三個閘門 + compileall
```

路徑深度規則：倉庫以 `Path(__file__).resolve().parents[D]` 推根目錄，`D` 是該檔距倉根的目錄層數。
`tools/` 內的審計腳本會掃全部 `.py`（`archive/` 除外）確認沒有寫錯深度——
這個檢查在發布前抓到 2 處會靜默寫錯位置的 off-by-one。

## 被刻意排除的內容

以下路徑在 `.gitignore` 中，**在原專案確實存在**但不進 Git：

| 路徑 | 為什麼不進 | 替代紀錄 |
|------|-----------|----------|
| `data/*`（除 MANIFEST、README） | 體積與授權 | `data/MANIFEST.json` |
| `models/*`（除 README） | 1.94 GB，放 HF | `models/README.md` |
| `research/data/`、`research/checkpoints/` | 原始資料與工具權重 | MANIFEST 的 counts 與 sha256 |
| `ensemble/outputs/` | 預測快取與提交 CSV（最大單檔 700 MB） | 定檔檔名與 SHA256 寫在程式註解與文件中 |
| `runs/`、`wandb/` | 訓練輸出、tensorboard | 關鍵 epoch 分數記錄於 `docs/ENSEMBLE.md` |
| 競賽原文 PDF、設計規格書、AI 協作檔 | 非公開素材 | 結論以本倉 docs 為準 |

`archive/` 的下半部（`failed_weights/`、`ensemble_outputs/`、`logs/`、`training/`、`docs/`）
列在 [`../archive/README.md`](../archive/README.md) 的「隨倉附上」欄——
失敗線有跡可尋，只是權重與 log 不在 Git 裡。

## 外部依存的位置

```
external/D-FINE/          ← 自行 clone，錨定 267a6da6
external/EdgeCrafter/     ← 自行 clone，錨定 5085388d
```

兩個目錄不進 Git，但 LIVE 推論會 `sys.path.insert` 進去，
且 `configs/` 的 yml 需要複製到它們的設定目錄。指令見 [`reproduction.md`](reproduction.md) §2。

## 文件索引

| 檔案 | 內容 | 適合誰 |
|------|------|--------|
| [`results.md`](results.md) | 所有實測數字、統計檢定、溯源說明 | 想知道分數與它怎麼來的 |
| [`architecture.md`](architecture.md) | 管線圖、模組職責、契約常量、設計取捨 | 想改程式碼 |
| [`reproduction.md`](reproduction.md) | 環境、上游、資料、訓練、評估、常見失敗 | 想跑起來 |
| [`dataset-sources.md`](dataset-sources.md) | 四個資料來源的角色、規模、分布、對映結局 | 想知道資料怎麼處理 |
| [`negative-results.md`](negative-results.md) | 被否決的分支與它們的量化數據 | 想知道什麼別再試 |
| [`ENSEMBLE.md`](ENSEMBLE.md) | 融合實驗的過程記錄（含表與結論） | 想追溯取捨順序 |
| [`INFER.md`](INFER.md) | 定檔推論管線的規格書 | 要重跑提交 |
| [`SAHI_DESIGN.md`](SAHI_DESIGN.md) | 切片實驗的設計與失敗排查 | 好奇為什麼關掉 |
| [`SOURCES.md`](SOURCES.md) | 來源、版本、URL、SHA256、授權速查 | 查出處 |
| [`LICENSE_AND_ATTRIBUTION.md`](LICENSE_AND_ATTRIBUTION.md) | 授權、歸屬、免責 | 要引用或再散布 |
| [`CODE_REVIEW_W1.md`](CODE_REVIEW_W1.md) | 一輪程式碼審查的發現與處置 | 想知道已知缺陷 |
| [`STAGE1_VALIDATION_LOG.md`](STAGE1_VALIDATION_LOG.md) | letterbox／stitch 鏈路的驗證實驗 | 復現細節 |
| `research/docs/PHASE0_REPORT.md` | 資料盤點、對映決策、評估器自洽性 | 資料面第一手 |
| `research/docs/PHASE3_DISTILLATION.md` | 蒸餾分支的設計與結果 | 蒸餾相關 |
| `research/docs/PHASE4_AF_OTHERS_DESIGN.md` | AF／other 混淆的 loss 層設計 | 延伸方向 |
