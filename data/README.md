# data/ — 資料不隨倉附上，改由腳本取得 + MANIFEST 驗證

本倉**不含任何影像、標註與訓練資料**，原因有兩層：體積（留存資產實測約 11 GB）與授權
（MDImageNet 需官網註冊同意、SeaClear 與競賽測試集在留存資產中查無授權原文）。
[`MANIFEST.json`](MANIFEST.json) 記錄的是可驗證的身分資訊——數量、位元組數、SHA256、來源 URL 與授權狀態——
而不是資料本身。

## 三個根目錄（腳本一律以此為準）

路徑可在不修改程式碼的前提下用環境變數覆寫；`scripts/fetch_data.py --mkdirs` 會依此建立骨架。

| 常數 | 預設位置 | 內容 | 是否進版控 |
|---|---|---|---|
| `REPO_ROOT` | 倉庫根 | 程式碼、設定、文件 | 是 |
| `DATA_ROOT` | `<repo>/data`（`SEATRASH_DATA`） | **LIVE** split：訓練與評估實際讀取的檔案 | 否（僅 MANIFEST 與本檔） |
| `RESEARCH_DATA` | `<repo>/research/data`（`SEATRASH_RESEARCH_DATA`） | 原始資料集 + 衍生檔（圖庫、增強索引、統計） | 否 |
| `RUNS_ROOT` | `<repo>/runs`（`SEATRASH_RUNS`） | 訓練輸出、評估快取、log | 否 |

```bash
# 資料要放倉外磁碟時，指到你的實際路徑（以下是佔位範例，非本倉任何人的機器路徑）
export SEATRASH_DATA=/path/to/external/seatrash/data
export SEATRASH_RESEARCH_DATA=/path/to/external/seatrash/research/data
```

## 預期目錄結構

「實存」指留存資產快照中確實存在；「執行期產物」指當時產生但未被納入快照，需自行重建。

```
data/
├─ MANIFEST.json                      隨倉附上
├─ README.md                          本檔
└─ splits/                            LIVE，訓練設定直接指向這裡
   ├─ train_dcp.json                  15,741 圖／35,179 標註／34 類（含 DCP 合成影像）
   ├─ val.json                        1,512 圖／3,297 標註／34 類
   └─ images/{train,val}/             由 configs/splits/ 的 id 清單篩出

research/data/
├─ MDImageNet/
│  ├─ images/                         實存 3,430 檔（索引 15,127 張，快照僅留存部分）
│  ├─ train_label.json                官方標註：15,127 圖／32,189 標註
│  ├─ images_2048/                    執行期產物（resize 快取，`resize_mdimagenet_v2.py`）
│  └─ images_augmented/               執行期產物（增強快取，`precompute_augmentations.py`）
├─ TACO/                              僅供 DCP 圖庫；MIT
│  ├─ meta_df.csv                     實存，4,784 列標註索引
│  └─ data/                           實存 1,500 張 jpg + annotations.json
├─ SeaClear/Seaclear Marine Debris Dataset/
│  └─ dataset.json                    實存；授權狀態不明，預設停用
├─ marine-debris-yolo.v1i.coco/       未留存（8 類對映全部 DROP，故不影響結果）
├─ unified/                           衍生：yolo2coco.py 的 stratified 切分與 EDA 輸入
├─ external_dense_cp_bank/            衍生：manifest.json（2,996 物件）+ bank_stats.json
├─ splits_coco/annotations/           衍生：COCO 檔名副本，pycocotools 需要
├─ dense_cp_augmented/、cp_samples/、contact_sheets/   執行期產物
└─ test_profile.json                  衍生：競賽測試集的影像特性統計（2,092 張）
```

## 取得與驗證流程

```bash
python scripts/fetch_data.py --list            # 印出 MANIFEST 全部條目與狀態
python scripts/fetch_data.py --mkdirs          # 建立上述骨架
python scripts/fetch_data.py --weights         # 下載 url_verified=true 的外部預訓練權重
python scripts/fetch_data.py --verify-only     # 比對本機檔案的大小與 SHA256
```

`--verify-only` 會如實回報缺檔：本倉剛 clone 下來時預期看到「檢查 8 檔，不符 8 檔」，
因為資料與權重都要另行取得；這不是錯誤，是發布閘的設計。`--weights` 只動 `url_verified: true`
的條目（目前為 D-FINE-X obj2coco 與 SAM 2.1 hiera-large），其餘來源我們查不到當初的直接下載證據，
刻意不編造 URL。

重建衍生檔的順序（每步的輸入輸出都已對齊上面三個根）：

```bash
python research/scripts/yolo2coco.py                                  # unified/ 的 stratified 切分
python research/scripts/cut_dense_cp_bank.py                          # external_dense_cp_bank/
python research/scripts/sam2_mask_extractor.py                        # 尾部 10 類的 SAM2 mask
python research/scripts/phase1_dense_cp/dense_copy_paste.py           # data/splits/train_dcp.json + val.json
python research/scripts/precompute_augmentations.py                   # MDImageNet/images_augmented/
```

## 授權速查

| 來源 | 授權 | OSI | 本倉如何使用 |
|---|---|---|---|
| MDImageNet | CC BY 4.0 | 是 | 唯一訓練／評估資料集 |
| TACO | MIT | 是 | 僅 DCP 物件來源 |
| SeaClear | 自訂／未取得 OSI | 未確認 | 僅 DCP 物件來源，預設停用 |
| marine-debris-yolo.v1i.coco | CC BY 4.0（Roboflow Universe） | 是 | 8 類對應不上 34 類，全部 DROP |
| 競賽測試集 | 查無原文 | 未確認 | 只做自動化特性統計，未人工檢視、未隨倉附上 |

完整條目（含 bytes、SHA256、逐源 counts 與剔除數字）請讀 `MANIFEST.json`；
來源與授權的取證過程見 [`../docs/dataset-sources.md`](../docs/dataset-sources.md)。

---

## English

No images, annotations, or training weights are shipped — for size (≈11 GB in the retained archive) and for
license reasons (MDImageNet requires registration; SeaClear and the contest test set have no license text in
the retained assets). `MANIFEST.json` carries verifiable identity instead: counts, byte sizes, SHA256, source
URLs, and license status. Scripts resolve three roots — `DATA_ROOT` (`<repo>/data`, the LIVE splits actually
consumed by training), `RESEARCH_DATA` (`<repo>/research/data`, raw datasets plus derived artifacts), and
`RUNS_ROOT` — each overridable by environment variable. Use `scripts/fetch_data.py` (`--guide`, `--mkdirs`,
`--weights`, `--verify-only`, `--list`) to acquire and check what MANIFEST describes; only entries marked
`url_verified: true` are downloaded automatically, because we refuse to invent URLs for the rest.
