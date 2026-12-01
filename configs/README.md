# configs/ — 訓練設定與類別對應

本目錄的檔案是**本專案自己寫的**，不是上游 repo 的檔案。上游（D-FINE、EdgeCrafter）原始碼不隨本倉附上，
每份 yml 開頭註明了它所屬的上游、授權與我們對齊的 commit。

## 上游對應與放置路徑

把上游 clone 到 `external/` 後，將對應 yml 複製到「上游目標路徑」欄位指定的位置，才能讓 yml 內的
`__include__` 相對路徑解析成功。這些目標路徑是當時實際執行位置的紀錄，非推測。

| 本倉檔案 | 上游 | 上游目標路徑 | 用途 |
|---|---|---|---|
| `dfine/mdimg_detection.yml` | D-FINE `267a6da6d04c8ad52e54120692896515b9e55981` | `external/D-FINE/configs/dataset/mdimg_detection.yml` | 34 類資料集定義（`root: ./research/data/MDImageNet`） |
| `dfine/dfine_hgnetv2_x_mdimg.yml` | 同上 | `external/D-FINE/configs/dfine/custom/objects365/dfine_hgnetv2_x_mdimg.yml` | 主力訓練：D-FINE-X，stretch-960 |
| `dfine/dfine_hgnetv2_x_mdimg_letterbox.yml` | 同上 | 同上目錄 | T3 letterbox 重訓（`ResizeMaxEdge` + `PadToSize`，最終採用版） |
| `dfine/dfine_hgnetv2_x_mdimg_t1.yml` | 同上 | 同上目錄 | T1 夜間調參（8 epoch tune，**LIVE 0.7574 失敗**，保留為負面結果） |
| `ecdet/mdimg_dcp.yml` | EdgeCrafter `5085388d212e904af063e82124bd62cf6ba2f809` | `external/EdgeCrafter/ecdetseg/configs/dataset/mdimg_dcp.yml` | Dense Copy-Paste 訓練集定義 |
| `ecdet/ecdet_x_mdimg.yml` | 同上 | `external/EdgeCrafter/ecdetseg/configs/ecdet/ecdet_x_mdimg.yml` | ECDet-X 可執行訓練設定 |
| `ecdet/ecdet_x_mdimg_design.yml` | — | 不需放入上游 | 設定摘要（對應的內部草稿未隨倉附上，僅供閱讀） |

上游授權皆為 Apache-2.0：[D-FINE](https://github.com/Peterande/D-FINE)、
[EdgeCrafter](https://github.com/Intellindust-AI-Lab/EdgeCrafter)。

## 非 yml 的三份對應檔

| 檔案 | 內容 | 誰會讀它 |
|---|---|---|
| `class_mapping.json` | 外部資料集類別 → 本專案 34 類的白名單對應（含 `dropped`） | `research/scripts/yolo2coco.py`、`cut_dense_cp_bank.py`、`validate_class_mapping.py`、`phase1_dense_cp/dense_copy_paste.py` |
| `dataset_config.json` | 34 類 taxonomy（id → name）與尾類清單 | 同上，以及 `eval_map50.py` |
| `splits/split_train.json` | LIVE 訓練影像 id 清單，實測 13,615 筆 | `phase1_dense_cp/dense_copy_paste.py` |
| `splits/split_val.json` | LIVE 驗證影像 id 清單，實測 1,512 筆 | 同上 |
| `splits/seaclear_image_index.txt` | SeaClear 影像相對路徑索引，實測 8,610 行 | `dense_copy_paste.py`（僅取物件，SeaClear 授權不明故預設停用） |

三份 split 定義是**權威切分**：13,615 + 1,512 = 15,127 = MDImageNet 影像總數，兩者零重疊，
且逐 id 比對 `train_label.json` 零缺漏。由它們篩出的標註數分別為 28,892 與 3,297（合計 32,189）。
注意 `research/data/unified/mdimagenet_{train,val}.json` 是 `yolo2coco.py` 另行做的 stratified 切分，
與本切分只有 133 張重疊 —— 是不同的分割，不是同一分割的先後版本；訓練與評估以本目錄為準。

## 執行方式

```bash
git clone https://github.com/Peterande/D-FINE external/D-FINE
git -C external/D-FINE checkout 267a6da6d04c8ad52e54120692896515b9e55981
cp configs/dfine/mdimg_detection.yml external/D-FINE/configs/dataset/
cp configs/dfine/dfine_hgnetv2_x_mdimg_letterbox.yml external/D-FINE/configs/dfine/custom/objects365/
cd external/D-FINE && python train.py -c configs/dfine/custom/objects365/dfine_hgnetv2_x_mdimg_letterbox.yml
```

EdgeCrafter 同理，目標目錄為 `external/EdgeCrafter/ecdetseg/configs/`。
資料擺放位置見 [`../data/README.md`](../data/README.md)；權重見 [`../models/README.md`](../models/README.md)。

---

## English

These are **our** configs, not upstream files. Each yml header records which upstream repo it targets, its
license, and the exact commit we aligned to. Copy each file to the upstream destination path listed above so
that its `__include__` relatives resolve — the destinations are a record of where they actually ran, not a guess.
`class_mapping.json` and `dataset_config.json` define the 34-class taxonomy; `splits/` holds the authoritative
train/val image-id lists (13,615 + 1,512 = 15,127, zero overlap, verified against `train_label.json`).
