# SAHI 實驗設計：Slice-Aided Hyper Inference

## 1. 目標與動機

| 指標 | 當前基線 (WBF 1:1, iou=0.85) | 目標改善 |
|------|------------------------------|----------|
| mAP@0.5 | 0.7568 | +0.003 ~ +0.010 |
| AP_small | 0.009 | +0.020 ~ +0.050 |
| AR_small | — | 建立基準 |
| Cat 31/30/11/17 AP | 個別偏低 | 提升物體輪廓完整性 |

**核心假設**: 小物體在 960×960 全圖推論中佔少於 50 像素，被 anchors 覆蓋不足。SAHI 切片讓小物件在切片內佔較大比例，提升 detection quality。

## 2. 整體流程

```
┌─────────────────────────────────────────────────────────────┐
│                      Input Validation Set                    │
│                  val.json + MDImageNet/images                │
└──────────────────────────┬──────────────────────────────────┘
                           │
              ┌────────────▼────────────┐
              │   Per-Model SAHI Split  │
              │                         │
              │  D-FINE → dfine_slices  │
              │  ECDet  → ecdet_slices  │
              └────────────┬────────────┘
                           │
              ┌────────────▼────────────┐
              │   Slice-Level Inference │
              │  (每張圖 n 個切片)       │
              │                         │
              │  D-FINE: batched on GPU │
              │  ECDet:  batched on GPU │
              └────────────┬────────────┘
                           │
              ┌────────────▼────────────┐
              │  Slice Merge (intra)    │
              │  Class-aware NMS        │
              │  座標還原到原圖空間     │
              │                         │
              │  → dfine_merged         │
              │  → ecdet_merged         │
              └────────────┬────────────┘
                           │
              ┌────────────▼────────────┐
              │  Multi-Source Fusion    │
              │  Option A/B/C (見 §5)   │
              │                         │
              │  → final_fused          │
              └────────────┬────────────┘
                           │
              ┌────────────▼────────────┐
              │  COCO Evaluation        │
              │  mAP@0.5, AP_small      │
              │  AP_per_class           │
              │  AR_small               │
              └─────────────────────────┘
```

## 3. SAHI Slice 生成參數掃描

### 3.1 參數組合 (9 種)

| config_id | slice_size | overlap_ratio | grid_1000px | grid_800px |
|-----------|-----------|---------------|-------------|------------|
| s01 | 480 | 0.1 | 6×8 | 5×7 |
| s02 | 480 | 0.2 | 5×7 | 4×6 |
| s03 | 480 | 0.3 | 4×6 | 4×5 |
| s04 | 640 | 0.1 | 5×6 | 4×5 |
| s05 | 640 | 0.2 | 4×5 | 3×4 |
| s06 | 640 | 0.3 | 3×4 | 3×3 |
| s07 | 800 | 0.1 | 4×4 | 3×3 |
| s08 | 800 | 0.2 | 3×4 | 3×3 |
| s09 | 800 | 0.3 | 3×3 | 2×3 |

**起點配置**: `slice=640, overlap=0.2` (s05)。這是因為：
- 訓練時 anchor scale 基於 640~960
- overlap=0.2 提供 128px 邊界重疊，足夠捕捉跨邊界小物
- 對 1000px 影像產生 4×5=20 切片，推理 cost ≈ 18× single-image

### 3.2 座標映射規則

每個切片的 box 需要從 slice coords 映射回原圖 coords:

```python
def slice_to_original(box_xyxy, slice_row, slice_col, slice_h, slice_w, orig_h, orig_w):
    """將 slice 座標轉回原始影像座標"""
    # slice 在原圖的 top-left
    y_offset = slice_row * (slice_h - int(slice_h * overlap))
    x_offset = slice_col * (slice_w - int(slice_w * overlap))

    # 座標平移
    x1 = max(0, box_xyxy[0] + x_offset)
    y1 = max(0, box_xyxy[1] + y_offset)
    x2 = min(orig_w, box_xyxy[2] + x_offset)
    y2 = min(orig_h, box_xyxy[3] + y_offset)

    return [x1, y1, x2, y2]
```

關鍵：裁剪掉超出原圖邊界的座標 (`min(orig_dim, ...)`)。

## 4. 跨切片 Class-Aware NMS 合併

### 4.1 問題

同一物件出現在相鄰切片的交界處會產生 duplicate boxes。需要在還原座標後做 NMS。

### 4.2 策略: 分階段 NMS

```
Stage 1: 原圖級別 Class-aware NMS
  - 所有切片還原後的 boxes 先做 per-class NMS (IoU threshold = 0.5)
  - 保留高分 prediction，抑制同類別重複

Stage 2: (可選) IoU-dependent score adjustment
  - 位於切片邊緣的 box 稍微降權
  - 防止邊緣 artifact 主導融合
```

### 4.3 實現要點

```python
def merge_slices_by_image(all_slice_boxes, all_slice_scores, all_slice_labels, orig_w, orig_h):
    """
    Args:
        all_slice_boxes: list of (N_i, 4) np.float32 in original coordinates
        all_slice_scores: list of (N_i,) np.float32
        all_slice_labels: list of (N_i,) np.int64

    Returns:
        merged_boxes, merged_scores, merged_labels after class-aware NMS
    """
    # Concatenate all slice predictions
    boxes = np.vstack(all_slice_boxes)
    scores = np.concatenate(all_slice_scores)
    labels = np.concatenate(all_slice_labels)

    # Per-class NMS
    keep = batched_nms(
        torch.from_numpy(boxes).float(),
        torch.from_numpy(scores).float(),
        torch.from_numpy(labels).long(),
        iou_threshold=0.5
    )

    return boxes[keep], scores[keep], labels[keep]
```

## 5. SAHI 與 WBF 融合策略比較

### 選項比較矩陣

| 維度 | A: 4源 WBF | B: SAHI-only | C: 兩階段 |
|------|-----------|-------------|----------|
| **複雜度** | 高 (4 inputs) | 低 (1 input) | 中 (2 steps) |
| **計算 cost** | 最高 (~40× image) | 高 (~18× image) | 最高 (~40× image) |
| **mAP 潛力** | 理論最高 | 中等 | 接近 A |
| **實施風險** | WBF 對多輸入敏感 | 最低 | 中間 |
| **baseline 可比性** | 需新 baseline | 可直接比 | 可直接比 |
| **推薦順序** | 第 3 階段 | 第 1 階段 | 第 2 階段 |

### 建議採用順序

1. **先跑 B (SAHI-only)**: 直接評估 SAHI 本身的有效性。如果 SAHI merges 比現有的 WBF 1:1 好 > 0.003，就值得繼續。
2. **若 B 有正效果 → 上 C (兩階段)**: 用 SAHI merge 結果 + full-image 結果一起 WBF。
3. **最後試 A**: 如果 C 不夠好再加 flip sources 湊 4 源。

### 選項 C: 兩階段詳解

```
Intra-model slice merge:
  D-FINE-slice-NMS → dfine_merged
  ECDet-slice-NMS  → ecdet_merged

Cross-model fusion:
  dfine_merged + dfine_full + ecdet_merged + ecdet_full → WBF
                                    ↑
                          (已有 full-image cache)
```

此方式可以沿用現有 cache 作為 full-image 來源，減少推論量。

## 6. 評估計畫

### 6.1 主指標

| 順位 | 指標 | 門檻 |
|------|------|------|
| 1 | mAP@0.5 ≥ 0.7568 | >= current baseline |
| 2 | ΔmAP@0.5 ≥ +0.003 | acceptance criterion |
| 3 | AP_small ≥ 0.030 | +0.021 improvement |

### 6.2 附屬指標

| 指標 | 說明 |
|------|------|
| AP_small, AP_medium, AP_large | COCO area-based categorization |
| AR_small, AR_medium, AR_large | Recall variants |
| Per-class AP × 34 classes | 特別關注 Cat 31/30/11/17 |
| Boxes/image | 監控 false positive 增加 |

### 6.3 評分表格式

```
┌──────────┬──────────┬──────────┬──────────┬───────────┬─────────┐
│ Config   │ mAP@0.5  │ ΔmAP     │ AP_small │ Cats[31/30│ Boxes/img│
│          │          │          │          │ /11/17]   │         │
├──────────┼──────────┼──────────┼──────────┼───────────┼─────────┤
│ Baseline │ 0.7568   │ —        │ 0.009    │ 0.xx/0.xx │ 23.4    │
│ s05-640  │ ?        | ?        │ ?        │ ?         │ ?       │
│  +ovl0.2 │          │          │          │           │         │
└──────────┴──────────┴──────────┴──────────┴───────────┴─────────┘
```

## 7. 預期改善幅度 (保守估計)

基於文獻經驗和 small object detection 特性：

| 指標 | 保守估計 | 樂觀估計 | 依據 |
|------|---------|---------|------|
| mAP@0.5 | +0.003 | +0.008 | 取決於 overlap NMS 是否有效抑制 duplicates |
| AP_small | +0.025 | +0.060 | 切片放大小物比例是最直接效益 |
| AR_small | +0.015 | +0.040 | 召回率通常比 precision 更容易提升 |
| Cat 31/30/11/17 | +0.01~0.05 | +0.05~0.10 | 視這些 cat 的物體大小分佈 |

## 8. 實作優先序

### Phase 1: Core SAHI (今日設計，明日執行)

1. **Slice generator** — 根據 image size 動態計算 grid
2. **Inference wrapper** — 呼叫現有 `infer_dfine_single()` / `infer_ecdet_single()` per slice
3. **Coordinate mapper** — slice → original mapping
4. **Slice merger** — class-aware NMS across slices
5. **Evaluation harness** — COCO eval with extra metrics

### Phase 2: Parameter Sweep

6. 套入 9 組參數 (s01-s09)，記錄每組結果
7. 視覺化 heatmap: config vs metrics

### Phase 3: WBF Integration

8. 加入選項 C 的兩階段融合
9. 評估 vs full-image-only baseline

### Phase 4: Optimization

10. Batch inference per model (一次處理 N 個切片)
11. Parallel slice processing (CPU multiprocessing for I/O bound)
12. Flip augmentation on slices (額外 +1 倍成本)

## 9. 風險點與緩解措施

| 風險 | 影響 | 發生概率 | 緩解措施 |
|------|------|---------|---------|
| **Overlap 重複計算** | 同一物件在相鄰切片出現，NMS 可能無法完全消除 | 高 | overlap ≤ 0.2；嚴格 class-aware NMS |
| **Boundary 效應** | 被裁切的 box 面積不完整，NMS IOU 偏高誤刪 | 中 | 邊緣 box 降權 (edge penalty factor) |
| **GPU OOM** | 切片批量推理消耗大量 VRAM | 高 | 單張圖的切片逐個送 GPU，不 batch across images |
| **推理時間暴增** | 20 slices × 2 models × 1512 images = ~60K inferences | 高 | Phase 1 先用 quick mode (N=200 images) 驗證 |
| **WBF 對齊問題** | 如果 option A/C，slice boxes 與 full boxes 分數尺度不同 | 中 | 統一使用原始模型輸出的 confidence scores |
| **Cache reuse mismatch** | SAHI cache 格式與現有 cache 格式不一致 | 低 | 定義明確的 schema，分開目錄儲存 |

## 10. Cache 格式定義

SAHI 產生的 cache 與現有格式保持兼容但擴展欄位：

```json
{
  "image_id": 15742,
  "file_name": "0002bf0e80deaa6e.jpg",
  "ow": 1108,
  "oh": 1477,
  "source": "dfine_sahi",
  "config": "s05_640_0.2",
  "n_slices": 20,
  "boxes": [[x1, y1, x2, y2], ...],
  "scores": [0.85, 0.72, ...],
  "labels": [5, 12, ...]
}
```

新增欄位: `source`, `config`, `n_slices` 用於區分不同實驗設定。

## 11. 依賴與前置條件

- `sahi` pip package — 或使用自製 slice generator (減少依賴)
- `ensemble-boxes` — 已有，用於 WBF
- GPU memory: 至少 16GB (RTX 5090 = 24GB，應足夠)
- Disk space: SAHI cache ≈ 3× 現有 cache (約 2-3 GB)

## 12. 自製 vs sahi library 決策

| 維度 | 自製 slicer | `pip install sahi` |
|------|------------|-------------------|
| 依賴管理 | 零額外依賴 | +1 dependency |
| 控制力 | 完整控制 | 黑箱 behavior |
| 開發速度 | 較慢 (~2 hrs) | 較快 (~30 min) |
| Edge handling | 自己處理 | 可能有 edge case bug |

**建議: 自製 slicer**。Slice 邏輯本質上是座標平移 + 影像 crop，只有 ~30 行程式碼。不需要引入外部 library 帶來額外的維護成本和 version incompatibility 風險。
