# scripts/ 結構說明（所有 Python 程式碼）

> 2026-08-31：從 repo `scripts/` 遷入 `research/scripts/`（LIVE 評估器是根目錄 `eval_map50.py`）。

## 當前活躍腳本

| 檔案 | 用途 | 狀態 |
|------|------|------|
| `train_probe1_arm_v2.py` | 探針 #1 三臂訓練（v2 — 用 pre-computed cache）| ✅ 活躍 |
| `run_probe1_v2_all_arms.py` | 探針 #1 三臂 launcher | ✅ 活躍 |
| `precompute_augmentations.py` | 預計算 D-FINE augmentation 快取 | ✅ 活躍 |
| `verify_augmentation_cache.py` | 驗證 pre-computed cache 完整性 | ✅ 活躍 |
| `eval_cache_quality.py` | 快取 PSNR/SSIM/Model Consistency/Edge/Compression 評估 | ✅ 工具 |
| `eval_map50.py` | COCO mAP@0.5 評估（E4 四關自洽性）| ✅ 工具 |
| `eda_mdimagenet.py` | EDA（Phase 0）| ✅ 完成 |
| `inventory_sources.py` | 4 源資料盤點 | ✅ 完成 |
| `build_contact_sheet.py` | contact sheet 視覺化（E2 終審用）| ✅ 工具 |
| `cut_dense_cp_bank.py` | 切外部資料物件庫（含 SAM2 mask）| ✅ 完成 |
| `sam2_mask_extractor.py` | SAM2 mask 抽取（探針 #15）| ✅ 完成 |
| `resize_mdimagenet_v2.py` | 通用化預縮放腳本 | ✅ 工具 |
| `test_profile.py` | 測試集分佈探測（v6.1 §3.7）| ✅ 工具 |
| `validate_class_mapping.py` | class_mapping.json 驗證 | ✅ 工具 |
| `yolo2coco.py` | YOLO → COCO 轉換（含 schema 驗證）| ✅ 工具 |
| `watcher_sam2_after_probe1.py` | SAM2 自動啟動 watcher | 🗄️ 備用 |

## 未來探針 Scaffolds（待執行）

位於 `scripts/future_probes/`，**探針 #1 完成後才會執行**：

| 檔案 | 對應探針 |
|------|---------|
| `future_probes/train_rfs.py` | 探針 #4 RFS (Repeat Factor Sampling) |
| `future_probes/train_dense_cp.py` | 探針 #2 Dense CP v2 (基於 SAM2 mask) |
| `future_probes/train_neg_copypaste.py` | 探針 #5 NegCopyPaste |

## 歸檔

### 過時腳本
- `box_fix_v1~v5.py` — 5 個 JSON 修正腳本（debug 失敗歷程），**未隨倉附上**（原專案未納入留存快照），最終成功方案見下
- 其他 5 個（`resize_mdimagenet.py` v1、`train_probe1_arm.py` v1、`run_probe1_*_arms.py` v1 等）見 `archive/README.md`

### box_fix 歷程（已歸檔）
| 版本 | 檔名 | 失敗原因 |
|------|------|----------|
| v1 | `box_fix_v1_scale_only.py` | 統一 scale=960/1024，對小圖（≤1024）錯誤 |
| v2 | `box_fix_v2_correct_attempt.py` | 想從 image 實際尺寸推算，但策略錯誤 |
| v3 | `box_fix_v3_regenerate_doublescale.py` | 試圖完整重建但仍 double-scale |
| v4 | `box_fix_v4_rebuild_from_disk.py` | 從磁碟檔名推算，valid 但耗時 5+ 分鐘 |
| **v5 (最終)** | `box_fix_v5_fast_pure_math.py` | **純數學 0 I/O，2 分鐘完成，122,679 imgs / 261,369 anns / 0 OOB** |

v5 為最終版（純數學、零磁碟 I/O）。box_fix 系列屬一次性資料修復腳本，未隨倉附上；座標修復的原理與驗收記錄見 `docs/dataset-sources.md`。

## 引用慣例

腳本之間引用用：
```python
from scripts.eval_map50 import macro_mAP50
```

資料路徑用：
```python
REPO_ROOT = Path(__file__).resolve().parents[2]   # N 依腳本深度調整
DATA_ROOT = REPO_ROOT / "data"                    # 訓練產物走 RUNS_ROOT（可用 SEATRASH_RUNS 覆寫）
```
