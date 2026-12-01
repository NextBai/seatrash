# 來源速查（模型、資料、版本、授權）

本頁是「出處查核表」：每個來源給名稱、版本、連結、檔案大小、SHA256、授權，
以及**這個授權是本倉驗證過的、還是僅為轉述**。

驗證狀態只有三種，定義如下：

| 記號 | 意思 |
|------|------|
| **已驗證** | 本倉或留存資產內有直接證據（上游 clone 的 LICENSE 原文、或下載後的 SHA256 比對） |
| **轉述** | 數值來自當時的記錄，本倉無法重新向上游核對；使用前請自行確認 |
| **不明** | 留存資產中找不到授權原文，本倉不作任何主張 |

---

## 1. 上游程式庫

| 名稱 | 用途 | 倉庫 | 錨定 commit | 授權 | 驗證 |
|------|------|------|-------------|------|------|
| D-FINE | LIVE 來源 1 的訓練／推論框架 | https://github.com/Peterande/D-FINE | `267a6da6d04c8ad52e54120692896515b9e55981` | Apache-2.0 | **已驗證**（留存 clone 的 LICENSE 原文） |
| EdgeCrafter（ECDet） | LIVE 來源 2 的訓練／推論框架 | https://github.com/Intellindust-AI-Lab/EdgeCrafter | `5085388d212e904af063e82124bd62cf6ba2f809` | Apache-2.0 | **已驗證**（同上） |

兩者的原始碼不隨倉附上，需自行 clone  checkout 到上述 commit；
本倉 `configs/` 的 yml 要放進的位置見 [`../configs/README.md`](../configs/README.md)。

## 2. pip 相依（`requirements.lock`，生成於 2026-08-20）

| 套件 | 版本 | 在本專案的角色 |
|------|------|----------------|
| `torch` | 2.11.0+cu128 | CUDA 12.8 環境 |
| `torchvision` | 0.26.0+cu128 | 變換與 NMS |
| `numpy` | 2.4.6 | 數值 |
| `ensemble-boxes` | 1.0.9 | **WBF 融合**（輸入必須 [0, 1] 正規化） |
| `pycocotools` | 2.0.8 | 評估 |
| `rfdetr` | 1.9.3 | LIVE 來源 3（必須 pin，API 變動頻繁） |
| `albumentations` | 2.0.8 | 增強設定引用；隨倉程式碼未直接匯入 |
| `opencv-python` | 5.0.0.93 | 影像 I/O 與合成 |
| `Pillow` | 12.2.0 | 影像 I/O |

研究支線另外用到、但**未列入 lock** 的套件：`dfine`（pip 套件，與上游倉同名不同物）、
`rembg`＋onnxruntime、`scikit-image`、`imagehash`、`sam2`。
逐檔對應關係見 [`reproduction.md`](reproduction.md) §1。

## 3. 外部預訓練權重

| 名稱 | 大小（bytes） | SHA256 | 授權 | URL 驗證 |
|------|---------------|--------|------|----------|
| D-FINE-X obj2coco | 252,140,594 | `39361855c21f8c4757a9bb777a7ff134ae8aa110d0db67a374f081e44c2ce04b` | Apache-2.0 | **已驗證**（官方 release 直連） |
| SAM 2.1 hiera-large | 898,083,611 | `2647878d5dfa5098f2f8649825738a9345572bae2d4350a2468587ece47dd318` | Apache-2.0 | **已驗證**（Meta 官方直連 + HF repo） |
| ECDet-X Objects365→COCO | 200,357,826 | `be9c77cd4def8aadd0cc679944ba57412f363de2d44f7c6b900289e61316314c` | Apache-2.0 | **轉述**——由 EdgeCrafter 上游釋出取得，當時未記錄實際 URL |
| EC-ViT-S+（backbone 前置） | 117,070,244 | `d620be57e4c81e9ab4ec57b716f529bf5ade7a9e422d60d9c0722113bb7fa0be` | Apache-2.0 | **轉述**（同上） |

直連：
- https://github.com/Peterande/storage/releases/download/dfinev1.0/dfine_x_obj2coco.pth
- https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt
- https://huggingface.co/facebook/sam2.1-hiera-large

SAM 2.1 的使用紅線：**只產生 Dense CP 物件的 mask，不蒸餾進 backbone、不進入訓練或推論權重。**

## 4. 本專案訓練出的 checkpoint（LIVE 三源）

託管於 Hugging Face，位元組與 SHA256 由 `scripts/fetch_data.py --verify-only` 核對：

| 檔名 | 大小（bytes） | SHA256 |
|------|---------------|--------|
| `models/dfine/weights/dfine_x_mdimg_epoch35_best.pth` | 1,004,469,853 | `fa315784c4507d8f573497ded6f6cc3d1fbe69e511db594e2e6f49d71bd3aa2d` |
| `models/ecdet/weights/ecdet_x_mdimg_best.pth` | 799,959,213 | `e08a6bfa0ff1b829af8c384b069f3f84847ecf496e7ea9211db98a9c5f03fd95` |
| `models/rfdetr/weights/checkpoint_best_ema.pth` | 137,791,121 | `30be26bd90250107a773ef1eee85a025045febf6bcc9051f182b0e5057db89d4` |

合計 1,942,220,187 bytes。倉庫位址與載入方式見 [`../models/README.md`](../models/README.md)。

## 5. 資料集

| 名稱 | 發布者／來源 | 授權 | 驗證 | 隨倉 |
|------|--------------|------|------|------|
| MDImageNet | 國家海洋研究院 NAMR，https://mdimagenet.namr.gov.tw | CC BY 4.0 | 官方平台直連**已驗證**；授權條款依發布頁面 | 否 |
| TACO | `https://taco.paulinzari.it`（2026-12-01 查證：網域已無 DNS 記錄，Wayback 無快照） | 記錄為 MIT | **轉述**（本倉未重新驗證授權原文；首頁已失靈，見 `dataset-sources.md` TACO 節） | 否 |
| SeaClear Marine Debris Dataset | 留存標註的 `images[].url` 指向 app.supervise.ly 工作區 `h5un6l2bnaz1vj8a9qgms4` | — | **不明**（無授權原文） | 否 |
| `marine-debris-yolo.v1i.coco` | Roboflow Universe（各別授權） | — | **轉述**；對映檢查全數 DROP，未影響結果 | 否 |
| 競賽 prelim test set（2,092 張） | 主辦方 | 未公開授權 | 不合散布條件 | 否 |

標註檔身分（大小／SHA256／筆數）在 `data/MANIFEST.json`，
角色與處理方式在 [`dataset-sources.md`](dataset-sources.md)。

## 6. 名詞對照

| 簡稱 | 全稱／實際物件 |
|------|----------------|
| D-FINE | 上游倉 `Peterande/D-FINE`；LIVE 用 HGNetv2-X 變體 |
| ECDet | EdgeCrafter 的偵測器（EC-ViT backbone）；本專案用 X 規模 |
| RF-DETR-L | `rfdetr` 套件的 Large 模型（DINOv2 backbone） |
| WBF | Weighted Boxes Fusion（`ensemble-boxes`） |
| Dense CP | Dense Copy-Paste：以摳出的單物件合成到 train split 背景 |
| F3 / F4 | 驗證集閘門跑 / 測試集提交（F4 = 已上傳的那一份） |
| H1 | 3 源 vs 2 源的 1,000 次 bootstrap 檢定 |
| Z0 / Z0b / Z2 / Z3 | RF-DETR-L 的評估與重訓序列（Z3 v3 為最終版） |
| U1–U5 / Q1–Q3 / S1–S4 / N1–N2 / P2 / G1–G3 / M1–M4 / R2–R3 | 各條排查與實驗線編號，含義見 `ENSEMBLE.md` 表格 |

## 7. 這頁刻意沒有的東西

- **未記錄的 URL 不補連結。** 兩顆 ECDet 前置權重只能標「轉述」，
  我不會為了表格好看去猜一個看起來合理的發布頁。
- **不用內部文件編號當依據。** 早期記錄引用了規劃文件的章節與查證流水號，
  那些檔不在公開發布範圍內，對讀者沒有驗證價值，故本頁改以「本倉可見證據」為準。
- **授權不寫推測。** SeaClear 的授權狀態為「不明」，並據此在發布版本中停用。
