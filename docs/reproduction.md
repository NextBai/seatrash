# 復現指南

從零把本倉還原成可執行的狀態，並重跑「驗證集評估」與「測試集提交」兩條鏈路。
本指南分三種可信度，每段都標明屬於哪一種：

- **【本機實測】**：在作者的 RTX 5090 工作機上實際跑過並留下數字。
- **【腳本內預估】**：數值來自腳本或文件裡寫下的估計，不等於獨立量測。
- **【需自行補足】**：本倉刻意不隨附（資料、權重、上游原始碼），照著做就能接上。

---

## 0. 前提

| 項目 | 值 |
|------|-----|
| Python | 3.12（本倉在 3.12.10 驗證匯入與編譯） |
| GPU | 單張 RTX 5090 32 GB，BF16 AMP【本機實測】 |
| 作業系統 | Windows 為原始開發環境；指令以 POSIX 寫法為主，`research/scripts/_setup_coco_data.ps1` 是當時的 PowerShell 版本 |
| 倉庫根 | 記為 `$REPO`，以下相對路徑皆自此出發 |

三個根目錄與對應環境變數（所有隨倉腳本都改用這套寫法）：

| 變數 | 預設值 | 內容 |
|------|--------|------|
| `SEATRASH_DATA` | `$REPO/data` | LIVE 切分（`splits/val.json`、`splits/train_dcp.json`、`splits/images/`） |
| `SEATRASH_RESEARCH_DATA` | `$REPO/research/data` | 原始資料集與衍生檔（COCO 圖庫、unified split、profile） |
| `SEATRASH_RUNS` | `$REPO/runs` | 訓練輸出（D-FINE letterbox 訓練預設 `runs/dfine_letterbox/`） |
| `SEATRASH_TEST_DIR` | `$SEATRASH_DATA/test_dataset/prelim test set` | 競賽測試集影像目錄（目錄由 `scripts/fetch_data.py --mkdirs` 建立） |

## 1. 環境【需自行補足】

```bash
python3.12 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.lock
```

`requirements.lock`（生成於 2026-08-20）pin 了 torch 2.11.0+cu128、torchvision 0.26.0+cu128、
numpy 2.4.6、ensemble-boxes 1.0.9、pycocotools 2.0.8、rfdetr 1.9.3、albumentations 2.0.8、
opencv-python 5.0.0.93、Pillow 12.2.0。這是 **LIVE 推論鏈**所需的全部。

以 AST 掃過隨倉 `.py` 的匯入後，以下模組被研究腳本使用但未列進 lock，需要時自行安裝：

| 模組 | 使用位置 | 用途 |
|------|----------|------|
| `dfine` | `research/scripts/train_probe1_arm_v2.py`、`future_probes/` 3 支 | D-FINE 官方 pip 套件（preset 載入） |
| `rembg`（+ onnxruntime） | `research/scripts/phase1_dense_cp/dense_copy_paste.py` | U²-Net 物件摳圖 |
| `scikit-image` | `research/scripts/eval_cache_quality.py` | 快取品質檢查 |
| `imagehash` | `research/scripts/yolo2coco.py` | pHash 去重 |
| `sam2` | `research/scripts/sam2_mask_extractor.py` | 離線 mask 產生（非模型鏈） |

另：`albumentations` 在 lock 內但隨倉程式碼沒有直接匯入它，保留是因為外部訓練設定會引用。

## 2. 上游原始碼【需自行補足】

LIVE 推論與訓練都把兩個上游倉加進 `sys.path`，原始碼不隨倉附上。錨定 commit：

```bash
mkdir -p external
git clone https://github.com/Peterande/D-FINE external/D-FINE
git -C external/D-FINE checkout 267a6da6d04c8ad52e54120692896515b9e55981

git clone https://github.com/Intellindust-AI-Lab/EdgeCrafter external/EdgeCrafter
git -C external/EdgeCrafter checkout 5085388d212e904af063e82124bd62cf6ba2f809
```

兩個上游都是 Apache-2.0（以留存 clone 內的 `LICENSE` 原文確認）。
本倉 `configs/dfine/` 與 `configs/ecdet/` 的設定檔要放進上游對應目錄，
對照表見 [`../configs/README.md`](../configs/README.md)。

## 3. 資料【需自行補足，本倉不隨附】

```bash
python scripts/fetch_data.py --guide     # 取得指引
python scripts/fetch_data.py --mkdirs    # 建好預期目錄
python scripts/fetch_data.py --weights   # 下載可驗證的外部預訓練權重
python scripts/fetch_data.py --verify-only
```

MDImageNet 官網需要註冊與同意條款，沒有公開直連，所以 `--weights` 只處理
`data/MANIFEST.json` 中 `url_verified: true` 的檔案。剛 clone 完執行 `--verify-only`
會看到「檢查 8 檔，不符 8 檔」，這是預期結果（檔案還在你要下載的那一步）。
完整的身分資訊（數量、位元組、SHA256）都在 MANIFEST 裡。

## 4. 重建切分與訓練標註【本機實測】

依序執行（順序有意義，後面的輸入來自前面的輸出）：

```bash
# 4.1 YOLO 標註 → COCO，含 pHash 去重（產生 research/data/unified/，屬探針用的另一套切分）
python research/scripts/yolo2coco.py

# 4.2 LIVE 切分 → Dense Copy-Paste 合成訓練集
#     讀 configs/splits/split_{train,val}.json（隨倉附上），寫 data/splits/{train_dcp,val}.json
python research/scripts/phase1_dense_cp/dense_copy_paste.py --target 800 --seed 42

# 4.3 尾部類別圖庫（外部來源物件裁切 + SAM2 mask）
python research/scripts/cut_dense_cp_bank.py
python research/scripts/sam2_mask_extractor.py
```

`dense_copy_paste.py` 只從 **train split** 取物件與背景，驗證集的 1,512 張圖不會被合成資料污染；
切分本身（13,615 + 1,512 = 15,127，零重疊）是隨倉的權威定義，不需要重跑腳本就能核對。

## 5. 訓練【本機實測／腳本內預估混合】

| 來源 | 起訓腳本／設定 | 記錄 |
|------|----------------|------|
| D-FINE-X | `configs/dfine/dfine_hgnetv2_x_mdimg_letterbox.yml` → 上游 `external/D-FINE/tools/train.py` | epoch 35 best，`docs/STAGE1_VALIDATION_LOG.md` 記錄 letterbox 驗證 |
| ECDet-X | `configs/ecdet/ecdet_x_mdimg.yml` → 上游 `external/EdgeCrafter/ecdetseg/engine/trainer.py` | best checkpoint |
| RF-DETR-L | `research/scripts/rfdetr_l_train_z3_v3.py` | Z3 v3：batch 16、960 px、60 epochs |

RF-DETR-L 的 Z3 v3 執行條件（`docs/ENSEMBLE.md` Z3 段落）：

- 實測 GPU 佔用約 **24.6 GB VRAM（76%）**，util 74–99%【本機實測】。
- 每 epoch 8–15 分鐘、全程 8–15 小時為**腳本內預估**【腳本內預估】。
- 結果：`docs/ENSEMBLE.md` Z3 v3 條目記錄「ep 60 EMA `mAP@0.5:0.5` = 0.5572 at ep 33，
  ep 21 best_ema = best（Z0b mAP@0.5 = 0.6829），60 epochs 過長、後段過擬合」。
  該行的 `mAP@0.5:0.5` 是當時照抄訓練 log 的寫法，本倉不擅自解讀成 0.5 或 0.5:0.95 的口徑；
  可確定的是 LIVE 取用的檔案即 **epoch 21 的 `checkpoint_best_ema.pth`**。

## 6. 評估與推論【本機實測】

```bash
# 6.1 先證明評估器可用（四關自洽性，見 results.md §2）
python eval_map50.py --self-test

# 6.2 驗證集閘門（F3 gate：0.7659 ± 0.005）
python ensemble/scripts/optimized_inference.py --mode val

# 6.3 測試集提交（F4 同管線）
python ensemble/scripts/optimized_inference.py --mode test

# 6.4 任意目錄推論
python infer_submit.py --input <image_dir> --output <predictions.json>
```

已知量測：測試集 2,092 張在 batch 8 下 **7.28 img/s**（RTX 5090）【本機實測】。
`optimized_inference.py` 內建 `F4_ANCHOR_SHA256` 防護：若檢測到定檔提交檔將被覆寫會直接拒絕。

若要逐檔核對預測品質，`research/scripts/eval_cache_quality.py` 會比較快取框與 GT 的分布。

## 7. 常見失敗點

| 症狀 | 根因 | 對應記錄 |
|------|------|----------|
| 子集評估 mAP 掉到 ~0.03 | COCOeval 未設 `params.imgIds`，被 GT 全集稀釋 | `docs/ENSEMBLE.md` U1 |
| WBF 輸出為空或框全部退化 | 傳入 pixel 座標未正規化到 [0, 1]，被 clamp 成零面積 | `docs/ENSEMBLE.md` F3 |
| D-FINE 預測類別永遠只有 30 類 | 未從 `checkpoint['ema']['module']` 載入 EMA 權重 | `docs/ENSEMBLE.md` F1 |
| RF-DETR 提交出現 label ≥ 34 | 未過濾 backbone preset 的多餘類別 | `docs/ENSEMBLE.md` F2 |
| 訓練啟動後 log 空白、被誤判卡死 | launcher 與 train 腳本的 `LOG_DIR` 檔名不一致 | `research/ABLATION.md` 探針 #1 |
| Windows 下 `data/` 與 `Data/` 混用 | 大小寫不敏感檔案系統視為同一目錄 | `docs/INFER.md` §3 |

## 8. 測試與靜態檢查

```bash
python -m pytest                     # pytest.ini 已設定 testpaths = tests
python tools/zh_variant_scan.py      # 文件簡繁一致性閘門
python tools/repo_hygiene.py         # 絕對路徑、行尾、編譯檢查、代理檔
python tools/path_depth_audit.py     # 以 __file__ 推倉庫根的層數
```

`tests/` 用 AST 讀 `infer_submit.py` 與 `ensemble/scripts/optimized_inference.py` 的模組常數，
而不是 import 它們，所以跑測試不需要 torch、不需要 GPU，也不需要資料與權重。
六支測試檔各自鎖住一件事：兩條推論鏈的參數一致、指標契約（34 類 macro mAP@0.5 的 COCOeval 設定
與 `params.imgIds`）、taxonomy 與類別統計自洽、切分完整且不重疊、文件裡的數字對得上程式碼，
以及上面三個閘門本身仍如預期回報乾淨。

CI（`.github/workflows/ci.yml`）在 ubuntu-latest 跑這四項加 `compileall`，
並在 windows-latest 把 `pytest` 再跑一次——原始開發環境是 Windows，行尾與路徑大小寫在那邊才是原樣。
