# 資料來源與處理

本頁說明「用了哪些資料、各自扮演什麼角色、為什麼有些來源最後沒用上」。
所有數字來自 `data/MANIFEST.json` 與 `configs/`，並標明是否經過驗證。

> **本倉不隨附任何影像、標註或權重。** 體積約 11 GB，且第三方資料集需各自取得同意。
> 取得方式見 [`reproduction.md`](reproduction.md) §3，身分資訊（數量／位元組／SHA256）見
> [`../data/MANIFEST.json`](../data/MANIFEST.json)。

---

## 1. MDImageNet — 唯一主資料集

| 項目 | 值 |
|------|-----|
| 發布者 | 國家海洋研究院 NAMR（海洋委員會） |
| 平台 | https://mdimagenet.namr.gov.tw |
| 授權 | CC BY 4.0 |
| 標註檔 | `research/data/MDImageNet/train_label.json`（9,566,474 bytes） |
| SHA256 | `23dc675cc27765f790a7f0d97f23b36a28070e96ebf081394cdb0319f645c4ed` |
| 索引規模 | **15,127 張影像 / 32,189 個標註 / 34 類** |
| 留存快照 | 影像目錄實際 3,430 檔（索引值的 22.7%）——影像檔需自行自官網取得 |
| URL 驗證 | 已在留存資產中記錄（`url_verified: true`） |

兩點必須講清楚：

1. **規模差額。** 主辦新聞稿（2026-07-30）為 canonical，寫「逾 2 萬張影像 / 逾 4.2 萬個標註」；
   官網即時統計則是 19,635 影像 / 23,432 標註（多標註體系重複計數）。本專案實際拿到的
   `train_label.json` 是 15,127 / 32,189，與 canonical 差 **約 4,873 影像、9,811 標註**
   （拆解見 `research/docs/PHASE0_REPORT.md` §0）。當時的決策是「定案不回頭、不重跑，
   以文件義務記錄差額」，本倉沿用該決策。
2. **類別不可動。** 34 類 id 0–33 連續，taxonomy 由主辦方固定，任何自行合併或細分都會使成績不可比。

### 類別分布與尾部問題

以 `configs/dataset_config.json` 為準（`class_distribution` 加總 = 32,189，與標註數自洽）：

| 端 | 類別 | 實例數 |
|----|------|--------|
| 最多 | 26 `anthropogenic_fragment` | 6,107 |
| 次多 | 0 `plastic_bottle` | 5,641 |
| 最少 | **32 `aluminum_packaging`** | **13** |
| 次少 | 31 `non_food_plastic_container` | 62 |

頭尾比 **470×**。以 300 為尾部門檻共 9 個尾部類別，各別缺口（目標每類 800）：

| id | 類別 | 內部 | TACO | SeaClear | 合計 | 缺口 |
|----|------|------|------|----------|------|------|
| 20 | plastic_lid | 207 | 77 | 20 | 304 | 496 |
| 18 | toothbrush | 178 | 0 | 0 | 178 | 622 |
| 16 | fishing_gear | 169 | 0 | 0 | 169 | 631 |
| 33 | fish_trap_and_bait | 152 | 0 | 0 | 152 | 648 |
| 30 | non_pet_food_container | 144 | 9 | 0 | 153 | 647 |
| 23 | cigarette_pack | 139 | 0 | 0 | 139 | 661 |
| 17 | syringe_needle | 112 | 0 | 0 | 112 | 688 |
| 31 | non_food_plastic_container | 62 | 10 | 239 | 311 | 489 |
| 32 | aluminum_packaging | 13 | 62 | 0 | 75 | 725 |

其中 **18／16／33／23／17 五類完全沒有外部資料可借**，只能靠內部裁圖重複增強。
這張表是 Dense Copy-Paste 存在的理由，也是 32 類 `aluminum_packaging` 被標為
「extreme tail, Dense CP critical」的原因。

**「尾部」在本專案有兩套清單，本倉如實並列而不回頭統一。** 上表的 9 類來自
`configs/dataset_config.json` 的 `tail_classes`（門檻 300）。SAM2 補 mask 用的則是
`research/scripts/sam2_mask_extractor.py:54` 寫死的 `TAIL_10 = [2, 11, 15, 16, 17, 18, 22, 23, 28, 33]`，
兩套只有 5 類重疊（16、17、18、23、33）。差異不是筆誤：`TAIL_10` 的動機是 PHASE0 記錄的
「10 個 0 物件類需 SAM2 mask（探針 #15）」，指的是**外部圖庫對該類貢獻 0 個可用物件**，
而不是標註量最少。證據就在上面那組數字裡——`TAIL_10` 獨有的 5 類（2、11、15、22、28）
內部實例數分別是 412、449、1,715、2,174、1,159，全都是標註充足的類別，
它們缺的是外部素材而非自家影像。讀 `data/MANIFEST.json` 時請看欄位名
`sam2_mask_class_ids`，不要再把「tail」當成 300 門檻那一套。

### 影像特性

`configs/dataset_config.json` 的 `image_stats`（15,127 張全量統計）：

| 項目 | 值 |
|------|-----|
| 解析度中位數 | 1108 × 1477（**直向為主**：8,127 張） |
| 橫向 / 方幅 | 6,771 / 229 |
| 物件面積佔比 | small 0.3% / medium 12.6% / **large 87.1%** |

**87.1% 的實例屬於 large**，是本專案最重要的資料事實之一：它直接解釋了為什麼切片推論
（SAHI）在此賽完全沒有空間（見 [`negative-results.md`](negative-results.md)），
也解釋了為什麼訓練必須保留原圖長寬比（letterbox）而不是暴力拉成方形。

## 2. 外部來源：只做物件銀行，不做背景

Dense Copy-Paste 的規則是「外部來源只貢獻被摳出來的單一物件，不貢獻整張訓練圖」。
原因是領域差異：SeaClear 是水下 ROV 影像，MDImageNet 是海灘／陸域，
把水下背景直接餵進訓練會教錯分布。這條限制寫在
`configs/class_mapping.json` 的 `notes.seaclear_domain`。

### TACO

| 項目 | 值 |
|------|-----|
| 首頁 | `https://taco.paulinzari.it`（**已失靈**：2026-12-01 查證此網域無 DNS 記錄，Wayback Machine 亦無任何快照。倉內不改貼未經查證的替代位址，下載來源以留存標註檔本身為準） |
| 授權 | 記錄為 MIT（**本倉未重新驗證**，`url_verified: false`） |
| 標註 | `research/data/TACO/meta_df.csv`，501,007 bytes，SHA256 `af07401c…7e277` |
| 索引 | 4,784 列標註；留存快照影像目錄 1,500 檔 |
| 進入圖庫 | 1,385 個物件；剔除 1,251 筆 |
| 對映 | `configs/class_mapping.json` 的 `taco_to_mdimgnet` 共 32 條對應 |

### SeaClear Marine Debris Dataset

| 項目 | 值 |
|------|-----|
| 標註 | `dataset.json`，39,545,954 bytes，SHA256 `86ec4dd2…c47103` |
| 索引 | 8,610 張影像 / 31,555 個標註 / **40 類**（含動物、植物、機器人部件） |
| 拍攝 | ROV 水下，地點：克羅埃西亞 Bistrina／Jakljan／Lokrum／Slano、法國 Marseille（`README.txt`） |
| 來源線索 | `dataset.json` 的 `images[].url` 指向 app.supervise.ly 工作區 `h5un6l2bnaz1vj8a9qgms4` |
| 授權 | **留存資產中找不到授權原文**，`dataset.json` 亦無 license 欄位 → 本倉不聲稱任何授權狀態 |
| 進入圖庫 | 1,461 個物件；剔除 20,238 筆 |
| 對映 | 40 類中只有 13 條進入 `seaclear_to_mdimgnet`，實際可安全用於尾部類別的僅 7 類 |

因為授權狀態不明，SeaClear 在發布版本中**預設停用**。具體含義是兩件事：本倉不隨附其任何影像，
而 `scripts/fetch_data.py` 本來就不自動抓取任何資料集——它只下載 §5 列表中
`url_verified: true` 的預訓練權重，`license_osi_approved` 欄位僅用於列示與指引，不作為下載閘門
（設計原則第 3 條寫在腳本 docstring 裡）。若你已自行確認授權，手動把資料放進
`research/data/SeaClear/` 即可重建圖庫。
本專案確實用過它產生過圖庫物件，這一點在 `data/MANIFEST.json` 中保留為事實記錄，
而不是改寫成「沒用過」。

### Roboflow Universe（marine-debris-yolo.v1i.coco）

8 類對 34 類無可靠對映，**全部 DROP**（剔除 41,205 筆），未影響任何結果。
逐類結局見 `research/docs/PHASE0_REPORT.md` §2.2：`marine-debris` 是 super category、
`plastic` 過於泛化、`can`／`foam` 經 contact sheet 人工核對後剔除。
留存快照中已無此目錄，僅剩剔除統計。

## 3. 競賽測試集

2,092 張（`data/test_dataset/prelim test set/`，隨倉不附、未留存）。
規矩是**禁止人工檢視**，只做自動化影像特性分析（`research/scripts/test_profile.py` →
`research/data/test_profile.json`），作為增強參數校準的輸入之一。
本倉不含任何測試集影像、GT 或測試集上的類別統計。

## 4. 衍生檔（本倉不附，但可重建）

| 產物 | 產生方式 | 記錄 |
|------|----------|------|
| `data/splits/val.json` | `dense_copy_paste.py` 依 `configs/splits/split_val.json` 篩自標註檔 | 1,512 圖／3,297 標註／34 類 |
| `data/splits/train_dcp.json` | 同上（train + 合成影像） | 15,741 圖／35,179 標註 |
| `research/data/unified/*` | `yolo2coco.py`（seed=42，另一套 stratified 切分） | train 13,631／29,041；val 1,496／3,148 |
| `research/data/external_dense_cp_bank/` | `cut_dense_cp_bank.py` + `sam2_mask_extractor.py` | 2,996 物件 + 150 SAM2 mask = 3,146 檔 |
| `research/data/test_profile.json` | `test_profile.py` | 2,092 張分析，0 失敗 |

LIVE 切分（13,615 + 1,512）與 unified 切分是**兩套不同的分割**，僅 133 張重疊。
拿兩套數字互相比對會得出錯誤結論，這條警告也寫進 `data/MANIFEST.json` 的 policy。

## 5. 外部預訓練權重

| 名稱 | 位元組 | URL 驗證 | 授權 |
|------|--------|----------|------|
| D-FINE-X obj2coco | 252,140,594 | 已驗證 | Apache-2.0 |
| ECDet-X Objects365→COCO | 200,357,826 | 未記錄 URL | Apache-2.0（隨上游釋出） |
| EC-ViT-S+（backbone 前置） | 117,070,244 | 未記錄 URL | Apache-2.0（隨上游釋出） |
| SAM 2.1 hiera-large | 898,083,611 | 已驗證 | Apache-2.0 |

SHA256 全部列在 `data/MANIFEST.json` 的 `external_weights`，`python scripts/fetch_data.py
--weights` 會下載並比對前兩項與 SAM2；`--verify-only` 則核對本機已有檔案。

SAM 2.1 的紅線：**只用於產生 Dense CP 物件的 mask，不蒸餾進 backbone、不進入訓練或推論權重。**
本專案的三個 LIVE 來源都不含任何來自 SAM 的參數。

## 6. 授權摘要

| 來源 | 授權 | 能否再散布原始資料 |
|------|------|--------------------|
| MDImageNet | CC BY 4.0 | 需依原條款署名並保留來源連結；本倉選擇不散布 |
| TACO | 記錄為 MIT，未驗證 | 使用前自行確認 |
| SeaClear | 未知 | 不確定 → 停用 |
| Roboflow Universe 各別資料集 | 各別授權 | 未通過對映檢查，未使用 |
| D-FINE / EdgeCrafter / RF-DETR / SAM 2 | Apache-2.0 | 可，需保留版權聲明 |

完整授權與歸屬聲明見 [`LICENSE_AND_ATTRIBUTION.md`](LICENSE_AND_ATTRIBUTION.md)。
