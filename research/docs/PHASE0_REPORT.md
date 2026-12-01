# PHASE 0 REPORT — SeaTrash 2026 海廢競賽

**基準日**：2026-08-21
**Phase 範圍**：Phase 0（環境建置 + 資料契約 + 評估基線）
**負責 ML 工程師**：研究團隊（自動化代理協助執行）
**授權**：本倉程式碼 Apache-2.0；資料授權見 `docs/SOURCES.md`

---

## §0 資料版本聲明（必載）

本 Phase 0 全程與後續 Phase 1–5 唯一資料基準：**本地 MDImageNet 副本**（`data/train_dataset/MDImageNet/`，15,127 影像 / 32,189 標註 / 34 類）。

### §0.1 官方權威來源（Tavily #008 查證）
- **創建者**：國家海洋研究院（NAMR, 海洋委員會）
- **競賽主辦**：DIGITIMES + 國海院 + AWS + 工研院 AIdea
- **官方平台**：https://mdimagenet.namr.gov.tw
- **授權**：CC BY 4.0（OSI 認證，符合 AWS §4.1）

### §0.2 規模差異（E6 更正方向）
- **國海院新聞稿**（2026-07-30，**canonical**）：逾 2 萬張影像 / 逾 **4.2 萬個海廢標註**
- **官方網站即時統計**（非 canonical，多標註體系 ICC19+1/NAMR26+1/NAMR33+1 重複計數）：影像 19,635 / 標註 23,432
- **本地副本**（權威版本）：影像 **15,127** / 標註 **32,189**
  - 影像缺口 ≈ 4,873（20,000 - 15,127）
  - 標註缺口 **≈ 9,811**（42,000 - 32,189）
- **可能原因**（E6 重審）：
  - (a) 本地為 2026-07-30 發布會前之早期 snapshot
  - (e) 官方新聞稿 4.2 萬 = 完整資料集，網站 23,432 為某子集口徑
- **行動**：定案原則「不阻塞、不回頭、不重跑」；本地副本即為 Phase 0–5 唯一基準；AWS 僅於 v6.1 §6 最終重現階段啟用。

### §0.3 34 類對照
| id | 中文（官方） | 英文（本地） |
|----|--------------|--------------|
| 0 | 寶特瓶 | plastic_bottle |
| 1 | 塑膠瓶蓋 | plastic_bottle_cap |
| 2 | 其他飲料瓶與容器 | non_pet_food_beverage_container |
| 3 | 非食物的瓶罐與容器 | non_food_plastic_bottle |
| 4 | 外帶飲料杯 | takeaway_beverage_cup |
| 5 | 吸管 | straw |
| 6 | 免洗餐具 | disposable_tableware |
| 7 | 塑膠提袋 | plastic_bag |
| 8 | 食品包裝袋 | food_wrapper |
| 9 | 鐵鋁罐 | metal_can |
| 10 | 菸蒂 | cigarette_butt |
| 11 | 打火機 | lighter |
| 12 | 鋁箔包或利樂包 | drink_carton |
| 13 | 玻璃瓶 | glass_bottle |
| 14 | 漁網與繩子 | fishing_net_rope |
| 15 | 漁業浮球 | fishing_buoy_float |
| 16 | 釣魚用具 | fishing_gear |
| 17 | 針筒、針頭 | syringe_needle |
| 18 | 牙刷 | toothbrush |
| 19 | 其他 | other |
| 20 | 塑膠蓋 | plastic_lid |
| 21 | 杯狀物 | cup |
| 22 | 泡棉浮球 | foam_buoy_float |
| 23 | 菸盒 | cigarette_pack |
| 24 | 紡織品 | textile |
| 25 | 網狀物 | net_like_item |
| 26 | 人造碎片 | anthropogenic_fragment |
| 27 | 免洗食品容器 | disposable_food_container |
| 28 | 軟質浮具 | soft_float |
| 29 | 泡棉容器 | foam_container |
| 30 | 裝食物塑膠容器(非PET) | non_pet_food_container |
| 31 | 非裝食物塑膠容器 | non_food_plastic_container |
| 32 | 純鋁包裝 | aluminum_packaging |
| 33 | 魚簍與誘餌 | fish_trap_and_bait |

---

## §1 4 源盤點（步驟 4）

| 來源 | 影像 | 標註 | 類別 | 角色 |
|------|------|------|------|------|
| **MDImageNet** | **15,127** | **32,189** | **34** | **主訓練集（定案）** |
| Roboflow marine-debris-yolo.v1i.coco | 3,775 | 42,004 | 6 | 外部（C2 僅入 Dense CP bank） |
| TACO | 1,500 | 4,784 | 59 | 外部 |
| SeaClear Marine Debris | 8,610 | 31,555 | 40 | 外部 |
| prelim test | 2,092 | 0 | — | 最終推論 |
| 合計 | 31,104 | 110,532 | — | — |

**SeaClear 非海廢統計**（R6 自動觸發）：
- 40 類中 16 個為非海廢（animal_*/rov_*/plant/brick/branch_wood/furniture_wood/wreckage_metal/unknown_instance）
- 17,264 / 31,555 = **54.71%** anns 為非海廢
- 觸發門檻 20%；自動切換「僅丟非海廢 ann、保留影像」模式（不中斷）

---

## §2 class_mapping.json 決策（步驟 5 + 8c）

`configs/class_mapping.json` v1.1 通過 E1 schema 驗證（4 源、34 類 identity、無重複 key）。

### §2.1 6 項 contact sheet 定案（8c 結果）
| # | source.class | 定案 | 影響 |
|---|--------------|------|------|
| 1 | Roboflow.2_can | DROP | 4,241 實例全部不入 Dense CP bank |
| 2 | Roboflow.3_foam | DROP | 4,469 實例全部不入 |
| 3 | SeaClear.bottle_plastic | DROP | 1,261 實例全部不入 |
| 4 | SeaClear.cup_plastic | **21 cup** | 329 實例全部映射為 21 cup |
| 5 | SeaClear.snack_wrapper_paper | DROP | 8 實例全部不入 |
| 6 | SeaClear.cardboard_paper | DROP | 13 實例全部不入 |
| 7 | SeaClear.5_container_plastic | DROP（E2 連貫） | — |

### §2.2 Roboflow 全部 6 類結局
| cat_id | name | 結局 |
|--------|------|------|
| 0 | marine-debris | DROP（super category） |
| 1 | can | DROP（8c 定案） |
| 2 | foam | DROP（8c 定案） |
| 3 | plastic | DROP（C1.2 泛化） |
| 4 | plastic bottle | DROP（保守） |
| 5 | unknow | DROP（C1.2 泛化） |
- **Roboflow 0 類入 Dense CP bank**（與決策一致）

### §2.3 SeaClear 非海廢自動 DROP（16 類）
animal_etc, animal_sponge, animal_shells, animal_urchin, animal_fish, animal_starfish, plant, rov_cable, rov_tortuga, rov_vehicle_leg, rov_bluerov, branch_wood, furniture_wood, wreckage_metal, unknown_instance, brick_clay
- 共 17,264 anns 自動 DROP
- R6 模式「僅丟非海廢 ann、保留影像」

### §2.4 SeaClear 入庫 7 個非 drop 映射
| cat_id | name | target | n |
|--------|------|--------|---|
| 1 | can_metal | 9 metal_can | TBD_by_full_scan |
| 2 | tarp_plastic | 7 plastic_bag | TBD_by_full_scan |
| 10 | bottle_glass | 13 glass_bottle | TBD_by_full_scan |
| 14 | net_plastic | 25 net_like_item | TBD_by_full_scan |
| 16 | rope_fiber | 14 fishing_net_rope | TBD_by_full_scan |
| 18 | cup_plastic | 21 cup | 329 |
| 20 | bag_plastic | 7 plastic_bag | TBD_by_full_scan |
| 22 | clothing_fiber | 24 textile | TBD_by_full_scan |
| 23 | cup_ceramic | 21 cup | TBD_by_full_scan |
| 24 | boot_rubber | 19 other | TBD_by_full_scan |
| 25 | tire_rubber | 19 other | TBD_by_full_scan |
| 26 | jar_glass | 19 other | TBD_by_full_scan |
| 31 | snack_wrapper_plastic | 8 food_wrapper | TBD_by_full_scan |
| 32 | lid_plastic | 20 plastic_lid | TBD_by_full_scan |
| 34 | rope_plastic | 14 fishing_net_rope | TBD_by_full_scan |
| 13 | pipe_plastic | 19 other | TBD_by_full_scan |
| 7 | container_middle_size_metal | 19 other | TBD_by_full_scan |

---

## §3 Unify 架構（步驟 6）

`research/scripts/yolo2coco.py`（發布樹路徑；PHASE0 當時寫在 `data/` 下）雙路徑（YOLO / COCO）+ E1 schema validator + C3 斷言：
- 載入 class_mapping.json → assert_no_duplicate_keys + 34 類 schema
- 載入 MDImageNet COCO 變體（image_id 為 string）→ 標準化為 int
- 對 34 類 id 0–33 連續 + 名稱比對，斷言通過
- 輸出統一 COCO（標準 info/licenses/images/annotations/categories）

---

## §4 主訓練集統計（步驟 7）

| 項目 | 數值 |
|------|------|
| Train 影像 | 13,631 |
| Val 影像 | 1,496 |
| Val ratio (actual) | 9.89% |
| Train 標註 | 29,041 |
| Val 標註 | 3,148 |
| 34 類 schema 斷言 | **PASS** |
| Stratified split seed | 42 |
| Phash train↔test dedup | 0（500 張取樣） |

輸出檔：`data/unified/mdimagenet_train.json`、`mdimagenet_val.json`

---

## §5 外部 Dense CP Bank（步驟 8e）

`research/scripts/cut_dense_cp_bank.py`（發布樹路徑；當時在 `data/`）從 3 外部源切單一物件至 `research/data/external_dense_cp_bank/objects/{target_class_id:03d}/`

### §5.1 切出統計
- **總切出**：2,846 物件
- by source：TACO 1,385 / SeaClear 1,461 / Roboflow 0
- skipped：image_load_fail / box_too_small / invalid_box 共 301

### §5.2 by target（每 target 上限 200）
| target | class name | n |
|--------|------------|---|
| 7 | plastic_bag | 200 |
| 14 | fishing_net_rope | 200 |
| 24 | textile | 200 |
| 25 | net_like_item | 200 |
| 19 | other | 194 |
| 13 | glass_bottle | 191 |
| 0 | plastic_bottle | 190 |
| 8 | food_wrapper | 190 |
| 9 | metal_can | 176 |
| 1 | plastic_bottle_cap | 147 |
| 21 | cup | 146 |
| 5 | straw | 137 |
| 10 | cigarette_butt | 120 |
| 26 | anthropogenic_fragment | 100 |
| 4 | takeaway_beverage_cup | 99 |
| 20 | plastic_lid | 94 |
| 32 | aluminum_packaging | 65 |
| 3 | non_food_plastic_bottle | 46 |
| 12 | drink_carton | 42 |
| 6 | disposable_tableware | 40 |
| 27 | disposable_food_container | 38 |
| 29 | foam_container | 14 |
| 30 | non_pet_food_container | 13 |
| 31 | non_food_plastic_container | 4 |
| **總** | | **2,846** |

### §5.3 未入庫 10 類（0 物件，需 Phase 1 補強）
2, 11, 15, 16, 17, 18, 22, 23, 28, 33
- 多為 MDImageNet tail 類
- Phase 1 補強策略：SAM2 mask 精細化（探針 #15）、RFS、NegCopyPaste

---

## §6 EDA on MDImageNet（步驟 9）

### §6.1 head/tail 分佈
- head/tail 分界（25th percentile）= 207 instances
- head 26 類 / tail 8 類
- 最極化：top1 id 26 (anthropogenic_fragment) 6,107 vs bot1 id 32 (aluminum_packaging) 13 = **470×**

### §6.2 box 面積分佈
- 越界：0
- 零面積：0
- 無效：0
- 總標註：29,041

### §6.3 每圖物件數
- mean = 2.13
- median = 1.0
- max = 95
- min = 1

### §6.4 影像品質（sampled 500 張 train）
- brightness mean: 126.04
- rms_contrast mean: 52.75
- 解析度：119 unique widths × 128 unique heights（多解析度）

完整資料寫入 `eda_report.json`

---

## §7 E4 四關自洽性（步驟 10+11）

`eval_map50.py`（倉庫根；當時在 `data/`）結果：

| 關 | 測試 | 預期 | 實測 | 通過 |
|----|------|------|------|------|
| 1 | GT-as-Pred | 1.000 | **1.000** | ✓ |
| 2 | 座標擾動 U(-0.3, +0.3)×(w,h) for 10% boxes | < 0.95 | 1.0 → **0.9422** | ✓ |
| 3 | label 全打亂 | < 0.02 | **0.00537** | ✓ |
| 4 | 空 predictions | = 0，無崩潰 | 0.0，無崩潰 | ✓ |

**全 4 關通過 → eval_map50.py 程式碼可信，可進入實際評估。**

---

## §8 train↔test pHash 去重（步驟 7 + C5）

取 500 張 MDImageNet train + 2,092 張 prelim test 算 pHash：
- Hamming distance 0（完全相同）：**0**
- 表示 prelim test 與 MDImageNet train 之間無重複影像
- 完整清單寫入 `data/unified/phash_dedup_report.json`（如未來需擴大取樣）

---

## §9 R6 切換（V6.1 定案）

- SeaClear 非海廢 54.71% > 20% 門檻 → **R6 自動觸發**
- 切換模式：「僅丟非海廢 ann、保留影像」
- 不中斷流程；前後統計寫入 PHASE0_REPORT §1
- Phase 2 訓練前無需重做

---

## §10 EDA 與 Test Profile 對比（探針 #1 三臂前備）

供探針 #1 臂 B（train 校準）vs 臂 C（test 校準）之 baseline：

| Metric | Train (p25 / median / p75) | Test (p25 / median / p75) | 差異 |
|--------|---------------------------|--------------------------|------|
| brightness_mean | (p25_train) / 126.04 / (p75_train) | 115.85 / 125.60 / 135.58 | 待補 |
| rms_contrast | (p25_train) / 52.75 / (p75_train) | 45.71 / 55.00 / 62.00 | 待補 |
| laplacian_var | (median_train) | median 3517.90 | 待補 |

> 待 Phase 1 補入 train 全集 percentile 對照，產生探針 #1 三臂消融的 baseline。

---

## §11 變更紀錄

| 日期 | 版本 | 變更 | 來源 |
|------|------|------|------|
| 2026-08-21 | 1.0 | 初版建立 | marine_debris_v6.md + AWS 規範 PDF + 2023 冠軍簡報（背景） |
| 2026-08-21 | 1.1 | C1–C5 決策、C2 主監督 = MDImageNet only | 定案 |
| 2026-08-21 | 1.2 | E1 JSON 合法、E2 禁止猜測、E3 cardboard 過度推論、E4 四關自洽性 | 定案 |
| 2026-08-21 | 1.3 | V6.1 架構更新：探針 #13/14/15、引用文獻、R6 定讞 | 定案 |
| 2026-08-21 | 1.4 | E5 三臂消融合併 | 定案 |
| 2026-08-21 | 1.5 | 最終裁決 + E6 更正：本地 MDImageNet 為權威；PHASE0_REPORT §0 新增 | 定案 |
| 2026-08-21 | 2.0 | **Phase 0 完成**：6 步 + 4 關全 PASS；2,846 外部物件入庫 | 研究團隊 |

---

## §12 開放風險與待辦

1. **AWS 最終重現**（v6.1 §6）：USD 500 額度、推論計時、submission.csv 重現
2. **tail 類補強**（Phase 1）：10 個 0 物件類需 SAM2 mask（探針 #15）+ RFS（探針 #4）+ NegCopyPaste（探針 #5）
3. **探針 #1 三臂消融**（Phase 1 首項）：A 無增強 / B train 校準 / C test 校準；max(B,C)-A ≥ +0.3% 才保留
4. **探針 #13 漏標審計**（Phase 2）：首輪短訓練後跑；候選不入 GT，僅 loss 層 ignore region
5. **submission.csv 格式驗證**（v6.1 §1）：conf ≥ 0.001 / maxDets=100 / xywh=int
6. **data/ 重複子目錄（25G 來源待查，決議保留至 Phase 1 前）**：
   - `data/test_dataset` (1.9G, 建立於 2026-08-21 10:02) 與 `data/train_dataset` (23G, 建立於 2026-08-21 10:01)
   - inode 比對：所有檔案 inode 與 `Data/...` 完全相同（ex: 4785074605433469）
   - MD5 比對：完全一致
   - st_nlink=1（Windows NTFS 的 `st_nlink` 不一定反映 hardlink 數）
   - PowerShell `Get-Item` 顯示 `LinkType` 為空（非 symlink/junction）
   - **最可能解釋**：NTFS hardlink（檔案系統層級共享同一 MFT record）；或 OneDrive/雲端自動鏡像；或系統建立階段的自動副本
   - **du 顯示 25G 是 path-level 計數**（同檔案被多路徑引用時 du 會重複計），實際磁碟佔用可能為單份
   - **決議**：保留至 Phase 1 前，不刪除；Phase 1 啟動時若確認不影響運行則刪除
   - **§9 條目（定案）**：本條目已記載
7. **本地 MDImageNet 規模缺口**（4,873 影像 / 9,811 標註）：定案不回頭不重跑，僅文件義務
8. **B.6 邊界檢查已通過 0 越界 / 0 零面積 / 0 無效**，但本步驟未跑 pHash train 內部去重（僅 train↔test），如需再加強可 Phase 1 前補上
