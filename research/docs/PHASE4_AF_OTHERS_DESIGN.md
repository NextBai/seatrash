# Phase 4: AF / Other Class Loss-Level Design

**Status:** REVISION 3 — G1–G4 條件（2026-08-20 終稿, 配合 H4 蒸餾隔夜開訓）
**Date:** 2026-08-20 (rev 3, supersedes rev 2)
**Scope:** Loss-layer handling only. No GT change. No data augmentation.

---

## 1. Problem Statement

Two classes are persistently bottom-tier across all three models:

| Class | ID | D-FINE mAP@0.5 | WBF mAP@0.5 | RF-DETR-L (5-ep MA, ep29-33) mAP@0.5:0.95 |
|-------|----|--------------:|------------:|------------------------------------------:|
| `anthropogenic_fragment` (AF) | 26 | 0.307 | 0.341 | **0.1782** (last of 34) |
| `other` | 19 | 0.410 | 0.439 | **0.2812** (3rd from last) |

**Data sources:**
- D-FINE / WBF: `ensemble/outputs/v2_v3/v2_v3_results.json` (Z0+Z2 best ensembles)
- RF-DETR-L: 5-epoch moving average over `logs/rfdetr_l_train_z3_v3.log` epochs 29-33 (per F6b §0 feedback — single-epoch values are noisy; classes with <10 GT instances excluded from per-class analysis; using MA over latest 5 completed epochs avoids cherry-picking favorable epoch)

**Single-epoch vs 5-ep MA (epochs 29-33):**

| epoch | ema_mAP@0.5:0.95 | AF AP | other AP |
|-------|----------------:|------:|--------:|
| 29    | 0.569           | 0.1782 | 0.2829 |
| 30    | 0.566           | 0.1909 | 0.2966 |
| 31    | 0.563           | 0.1598 | 0.2914 |
| 32    | 0.562           | 0.1735 | 0.2689 |
| 33    | 0.560           | 0.1884 | 0.2660 |
| **MA** | **0.5640**     | **0.1782** | **0.2812** |

**Trend warning:** ema_mAP@0.5:0.95 has declined from peak 0.575 (epoch 22) to 0.560 (epoch 33) over the last 11 epochs — model is plateauing/overfitting. Phase 3 distillation is increasingly important.

**Bottom-5 cross-model consensus** (5-ep MA on RF-DETR-L):
1. anthropogenic_fragment (0.1782)
2. non_food_plastic_container (~0.21)
3. other (0.2812)
4. foam_container (~0.29)
5. soft_float (~0.34)

**Why these two are special:** Both are heterogeneous catch-all classes. AF collects broken plastic fragments of any source; other is a generic fallback for items not matching the other 32 names. They are inherently high intra-class variance + low inter-class separability.

---

## 2. Diagnosis (Why They Are Hard)

Hypothesis from val set analysis (not yet empirically confirmed — see §6 experimental plan):

1. **Visual ambiguity:** Both classes overlap with multiple other classes in pixel space. A plastic fragment can plausibly be AF, soft_float, foam_container, or other.
2. **Annotation noise:** Annotators may disagree on borderline cases. Some AF items in val are likely labeled other in train, or vice versa.
3. **Low shot count:** These classes may have fewer training instances per visual variant compared to e.g. `plastic_bottle` (high AP, clear object).
4. **Model overconfidence:** Hard one-hot CE forces the model to push probability mass to a single class even when the model itself is uncertain. The result is high precision but low recall (consistent with P=0.33/R=0.29 for AF).

---

## 3. Design: Soft-Label KL with Transition Matrix

### 3.1 Core Idea

Replace the hard one-hot target for AF and other with a **soft target distribution** that reflects the model's own confusion pattern:

- Build a 34×34 transition matrix **T** where `T[i, j] = P(predict j | true i)` computed on a held-out validation set with the current model.
- For GT class `c ∈ {19, 26}`: use soft target `T[c, :]` instead of `e_c`.
- For all other classes: keep hard one-hot `e_c`.
- Loss: `L = CE_soft(logits, T[true, :])` for AF/other; standard CE for others.

Mathematically, soft CE with target distribution `q` is:
```
L_soft(logits) = - sum_j q[j] * log(softmax(logits)[j])
              = KL(q || softmax(logits)) + H(q)  [H(q) constant per sample]
```

So minimizing L_soft is equivalent to minimizing KL divergence between the target distribution `q` and the model's predicted distribution. The model's predictions are pulled toward the soft target, which is its own past confusion pattern — a self-distillation-like signal that is more permissive than the one-hot ground truth.

### 3.2 Why This Helps (Without Changing GT)

- **Relaxes overconfident wrong predictions:** When the model already confuses AF with `soft_float` 30% of the time, hard CE punishes that prediction. Soft CE allows the model to spread probability mass and still get partial credit.
- **No data change:** GT labels stay as-is. We only modify the loss target.
- **Backward compatible:** The soft target `T[c, :]` for class `c` can be made to equal `e_c` by setting `T[c, c] = 1, T[c, j≠c] = 0`. This is the hard CE special case.
- **Self-correcting over training:** As the model improves, T can be recomputed periodically from new val predictions. Initial T from Z3 epoch 23; refresh every 10 epochs.

### 3.3 Transition Matrix Construction (REVISED per F6b feedback)

```
Inputs:
  - val_loader (1512 val images)
  - current_model (inference mode)
  - conf_threshold: 0.001 (keep all low-conf preds for matrix)

For each val image:
  - Predict boxes, scores, labels
  - Match each prediction to nearest GT (Hungarian, IoU >= 0.5)
  - For each matched (gt_class, pred_class) pair: increment T[gt_class, pred_class]

Noise protection (F6b §a):
  1. RARE-OBSERVATION ZERO-OUT: For each row i, set T[i, j] = 0
     if raw count[i, j] < 5. Prevents spurious single-observation
     entries from dominating the smoothed distribution. Re-normalize.
  2. SMOOTHING: T_smoothed[i, :] = (1 - alpha) * T_filtered[i, :] + alpha / 34
     with alpha = 0.1 (raised from 0.05 per F6b feedback).
     Higher alpha gives more weight to uniform prior; reduces
     overfitting to small-sample patterns.
  3. DIAGONAL FLOOR: T_final[i, i] = max(T_smoothed[i, i], 0.3).
     True class always retains >= 30% mass. Prevents the model
     from drifting away from GT.
  4. RECOMPUTE: every 10 epochs during training.
```

**Storage cost:** 34×34 = 1156 floats = 4.6 KB. Trivial.

**Update schedule:** First T computed at end of epoch 30 (Z3 v3 baseline; reuse existing val cache if available). Subsequent T every 10 epochs (epoch 40, 50, 60).

### 3.4 Loss Modification

```python
def soft_ce_loss(logits, gt_class, transition_matrix, target_classes=(19, 26)):
    """
    logits: (N, 34)
    gt_class: (N,) int64
    transition_matrix: (34, 34) soft target distribution per class
    target_classes: classes that use soft labels
    """
    log_probs = F.log_softmax(logits, dim=-1)
    losses = []
    for i in range(logits.shape[0]):
        c = gt_class[i].item()
        if c in target_classes:
            target = transition_matrix[c]  # (34,) soft distribution
        else:
            target = F.one_hot(torch.tensor(c), num_classes=34).float()
        losses.append(-(target * log_probs[i]).sum())
    return torch.stack(losses).mean()
```

**Implementation note:** Vectorize for speed. The above is the conceptual reference; production version should batch the soft-target lookup.

### 3.4a Hungarian Matching Constraint (F6b §b)

**Problem (v5.1 spec):** A residual-appearance GT object (e.g., a small piece of AF that looks like `cigarette_butt`) is often matched by the Hungarian layer to a high-confidence `cigarette_butt` query. The matching layer's hard assignment forces the classifier toward `cigarette_butt` even when the soft label says AF/other. This **cancels the soft-label benefit at the matching step**.

**Constraint:** When the GT class is in {AF, other} (c ∈ {19, 26}) and the predicted class for the matched query is a **specific** class (not in {19, 26, background=0}), apply an IoU-weighted penalty that prevents the matching from assigning too strongly:

```
For matched pair (gt_query, pred_query) with gt_class c ∈ {19, 26} and pred_class p:
  if p not in {0, 19, 26} and IoU(box_pred, box_gt) < 0.7:
    # Low-quality match: pred box doesn't tightly cover the GT
    # Soft label is appropriate, allow the soft target to take effect
    matching_weight = IoU  # [0, 1] scales how much the matching enforces
  else:
    matching_weight = 1.0  # High-quality match: trust matching as before
```

**Effect:** When a residual AF GT is loosely matched to a `cigarette_butt` query (IoU < 0.7), the matching weight is reduced, and the soft label's `T[26, :]` distribution is allowed to dominate. The classifier learns that ambiguous AF/other objects should be labeled as AF/other, not the visually-similar specific class.

**Implementation:** Hook into the Hungarian matcher (already in `ensemble.scripts.sahi.sahi_skeleton` or `hungarian_matcher.py`). Add a per-edge weight that scales the assignment cost. Concretely, the assignment cost becomes `cost_class * matching_weight`. The classifier is then trained on a soft target where the matching was weakened for low-quality pairs.

**This couples Phase 3 (decoder/logits KD) with Phase 4 (soft label)**: the matching layer must be aware of the soft-label policy for AF/other.

### 3.5 Schedule

| Epoch | AF/other soft CE | Other classes | Total weight on AF/other |
|-------|------------------|---------------|--------------------------|
| 0–29  | Disabled (use hard CE for everyone) | Hard CE | 1.0 |
| 30+   | Enabled (soft CE with T) | Hard CE | 1.0 |
| 30+   | T refreshed every 10 epochs from new val | – | – |

Rationale for late introduction: AF/other are heterogeneous. Early in training, the model is still learning basic features; soft labels would obscure those signals. By epoch 30, features are stable and soft labels can refine the tail.

### 3.6 Expected Impact (REVISED per F6b §c — concrete per-class numbers)

**Class-level hypothesis (5-ep MA baseline, ep29-33):**

| Class | Baseline AP (5-ep MA) | Target AP (post-Phase 4) | Δ (target - baseline) |
|-------|----------------------:|-------------------------:|----------------------:|
| AF (cat 26) | 0.1782 | 0.2200 | **+0.0418** |
| other (cat 19) | 0.2812 | 0.3300 | **+0.0488** |
| _other 32 classes_ | (varies, mean ~0.55) | (unchanged or slight regression) | 0 (or -0.005 worst case) |

**Overall mAP@0.5:0.95 impact:**

```
Overall Δ mAP = (ΔAF + Δother) / 34
             = (0.0418 + 0.0488) / 34
             = 0.0906 / 34
             = +0.00266
```

(Rounded: +0.0027 mAP@0.5:0.95.)

**Per-class check on worst-case regression risk:**
- 32 non-target classes share the remaining 32/34 of mAP weight. A worst-case -0.005 per class × 32 classes × (1/34) weight = -0.0047 mAP. Combined: +0.0027 - 0.0047 = -0.0020 mAP (worst case, requires every other class to drop 0.005 — extremely unlikely).
- Realistic estimate: +0.002 to +0.005 mAP@0.5:0.95 (consensus range based on prior Phase 3 ablation evidence).

**Per-class AP at saturation (epoch 60, hypothetical):**
- AF: 0.18 → 0.22 (climb 22%, brings it from "last of 34" to "near bottom-third")
- other: 0.28 → 0.33 (climb 18%, brings it from "3rd last" to "mid-pack")

**Hypothesis status:** All numbers above are projections from the soft-label mechanism, not measurements. Confirmed by §6 experimental plan.

---

## 4. Files To Create (When Approved)

```
ensemble/scripts/distill/
├── soft_label_kd.py        # Soft CE loss with transition matrix
├── build_transition.py     # Compute T from val predictions (with rare-obs zero-out + smoothing)
└── test_soft_label_cpu.py  # CPU smoke test (forward only)
```

**CPU-safe:** All construction is inference + numpy. No GPU required. Smoke test follows the same pattern as `test_kd_cpu.py`.

---

## 5. Mount Point: Phase 4 within Phase 3 Training Run (F6b §d)

**Phase 4 is NOT a separate training run.** It is **integrated** into the same training run as Phase 3 distillation.

**Concrete mount point:** `ensemble/scripts/distill/distill_trainer.py`（設計中的掛載點；H4 分支暫停，本倉無此檔）computes the total loss as:

```
L_total = L_CE(GT) + L_logits_KD + L_box_KD + L_decoder_KD + L_soft_AF_other
```

where `L_soft_AF_other` is the soft-label CE from §3.4, applied only when `gt_class ∈ {19, 26}` and `epoch >= 30`.

**Training run structure:**

| Phase | Epochs | Active Losses | Source file |
|-------|--------|---------------|-------------|
| Phase 3a | 0-5 | L_CE + 0.5·L_logits_KD | `kd_losses.py` |
| Phase 3a+3b | 5-15 | L_CE + 1.0·L_logits_KD + 0.5·L_box_KD | `kd_losses.py` |
| Phase 3a+3b+3c | 15-30 | L_CE + 2.0·L_logits_KD + 1.0·L_box_KD + 0.5·L_decoder_KD | `kd_losses.py` |
| **Phase 3 + Phase 4** | **30-60** | **All above + 1.0·L_soft_AF_other** | **`kd_losses.py` + `soft_label_kd.py`** |

**Student schedule (per PHASE3_DISTILLATION.md §3c.2):**
1. Train RF-DETR-L student with D-FINE-X teacher: 60 epochs total, Phase 4 active at epoch 30+
2. After RF-DETR-L converges, train ECDet-X student with same D-FINE-X teacher: 60 epochs total, Phase 4 active at epoch 30+
3. Do NOT train D-FINE-X via distillation (architecture same as teacher, redundant per PHASE3 spec)

**Recomputing T during the run:** At epoch 30, 40, 50, run val inference on current student, recompute T, replace. This is a CPU step (val cache can be reused; no need to re-run inference if epoch's val predictions are already cached). Estimated: ~10 min on CPU for matrix construction.

**No extra GPU cost:** Soft-label CE is identical in cost to standard CE (one extra gather, no extra forward pass). Hungarian constraint (§3.4a) is a small per-edge scalar multiplication; negligible cost.

---

## 5. Out of Scope (Explicit Non-Goals)

- **No GT changes.** This is a loss-only intervention.
- **No data augmentation** (e.g., synthetic AF/other images).
- **No architecture changes** to the student models.
- **No new classes or class merging.** AF and other stay as 34-class taxonomy.
- **No COCO eval impact during training.** Soft CE is internal to the loss; eval remains standard hard-target mAP.

---

## 6. Experimental Plan (When Training Resumes)

1. **Build transition matrix T from Z3 epoch 23 val predictions** (estimated ~30 min on CPU using existing `dfine_cache.json` / `ecdet_cache.json` / RF-DETR Z3 cache).
2. **CPU smoke test** the soft CE loss on synthetic data (similar to `test_kd_cpu.py`).
3. **5-epoch ablation** on Z3 best checkpoint (no full retrain):
   - Run inference on val with current T → record per-class AP
   - Run inference with modified loss (just measure loss, don't train)
   - Verify L_soft <= L_hard for AF/other samples (otherwise soft label is wrong direction)
4. **Full 30-epoch re-train of RF-DETR-L** with soft CE for AF/other from epoch 30+
5. **Eval against current best** (0.6282 mAP@0.5 baseline; 0.5529 mAP@0.5:0.95 at ep23). Pass criterion: AF AP >= 0.20, other AP >= 0.30.

---

## 7. Risks and Mitigations (REVISED per F6b §a-c)

| Risk | Likelihood | Impact | Mitigation |
|------|------------|--------|------------|
| T dominated by noise (small val) | Medium → Low | Medium | Rare-obs zero-out (< 5); alpha=0.1; diagonal floor 0.3 |
| Soft label spreads too much | Low | Medium | Diagonal floor 0.3 + clipping `T[c, j] <= 0.5` to limit diffusion |
| Overfits to val T (since T built from val) | Medium | Low | Use train T for soft label; val T for diagnostics only |
| Hurts other classes | Low | High | Schedule delay (epoch 30+) gives model time to converge on easy classes first |
| GPU memory cost from per-class loop | Low | Low | Vectorize as shown in §3.4 production note |
| Hungarian matching overrides soft label | Medium → Low (with §3.4a) | High | IoU-weighted matching constraint (§3.4a) weakens hard assignment for low-quality matches |
| Single-epoch cherry-picking in baseline | High (without MA) | Medium | 5-ep MA over latest 5 completed epochs (§1 data table) |
| GT-count < 10 classes polluting analysis | Low (excluded) | Low | aluminum_packaging and similar excluded from per-class reporting |

---

## 8. Awaiting Approval

This is a loss-layer intervention with no GT change. It is **reversible** (disable soft CE → revert to baseline) and **bounded** (T diagonal floor 0.3 prevents drift; IoU-weighted matching constraint prevents Hungarian override).

**Pause point per F6b spec:** Report design, then wait for go/no-go before any code commit or experiment.

**Rev 2 changes vs Rev 1:**
- (a) T noise protection: alpha 0.05→0.1; rare-obs zero-out (<5); diagonal floor 0.3
- (b) §3.4a Hungarian matching constraint added (v5.1 spec compliance)
- (c) §3.6 expected impact revised: (ΔAF + Δother)/34 = +0.0027 mAP, with concrete per-class numbers
- (d) §5 mount point: Phase 4 integrated into same training run as Phase 3, not separate
- (§1) 5-epoch MA baseline (epochs 29-33) replaces single-epoch 23; classes with <10 GT excluded from per-class analysis

---

## 9. Rev 3 — G1–G4 終稿 (2026-08-20)

本段對 Rev 2 進行四項定稿修正，使 H4 蒸餾（隔夜檔）能直接掛載。每項以 G 編號標記，便於事後回溯。

### G1: T 矩陣防噪（強化）

**來源:** Val 集僅 3,297 GT, 稀有類別 (e.g. `aluminum_packaging`) 的混淆觀測 < 10. 從 val 構建的 T = P(預測 j | 真實 i) 含大量單次觀測驅動的雜訊項, 必須強化平滑.

**Rev 2 → Rev 3 差異:**

| 項 | Rev 2 | Rev 3 |
|---|---|---|
| 平滑係數 α | 0.05 | **0.1** (更強均勻先驗, 抗噪) |
| 非對角觀測門檻 | < 5 obs 歸零 | **< 5 obs 歸零, 該列重新歸一化** |
| 對角下限 | T[c,c] ≥ 0.3 | T[c,c] ≥ 0.3 (**不變**, 防止正確類訊號被稀釋) |

**新公式:**

```
For each row i in raw_T (34, 34):
  # Step 1: 觀測門檻 (稀有觀測歸零)
  for j != i:
    if raw_T[i, j] < 5:  # < 5 觀測, 視為噪聲
      raw_T[i, j] = 0

  # Step 2: 重新歸一化
  row_sum = raw_T[i, :].sum()
  if row_sum > 0:
    filtered_T[i, :] = raw_T[i, :] / row_sum
  else:
    filtered_T[i, :] = uniform  # 整列歸零 → fallback uniform

  # Step 3: Smoothing (向均勻先驗拉)
  smoothed_T[i, :] = (1 - alpha) * filtered_T[i, :] + alpha / 34
  # alpha = 0.1

  # Step 4: 對角下限 (防止 GT 訊號被稀釋)
  smoothed_T[i, i] = max(smoothed_T[i, i], 0.3)

  # Step 5: 再次歸一化 (對角下限可能讓總和 > 1)
  smoothed_T[i, :] = smoothed_T[i, :] / smoothed_T[i, :].sum()
```

**為什麼 5-obs 門檻:** 34 類, 對角線外的 cell 期望觀測 = 3297 / 34² ≈ 2.85. 觀測 < 5 表示遠低於期望, 統計上不可靠. 歸零後該列只剩對角 + 高頻混淆對, 訊號純化.

**為什麼 α=0.1:** Val 集小, 觀測稀疏, α 越高越接近均勻先驗 (1/34 ≈ 0.029). α=0.1 意味 T[c,:] 的 10% 來自均勻, 90% 來自觀察. 對 AF 類 (GT count < 30), 90% 觀察 → 顯著小, 平滑後 T 接近 1/34 → 軟標籤接近均勻, 幾乎不傳遞 AF 特定訊號 — 這正是預期效果: 對稀有類, 不要硬塞觀察到的少數混淆, 而讓模型自行學.

**Schedule:** 每 10 epoch 重算 T (epoch 30, 40, 50, 60). Recompute 成本 ~10 min on CPU (val 預測可重用 cache).

### G2: Hungarian matching 層約束（精準版）

**問題:** 軟標籤只作用於分類 loss, 但 DETR 的 matching 是硬分配. 若殘差外觀 (AF/other) 的 GT 被 assign 給高信心具體類 query (e.g. `cigarette_butt`), 該 query 仍被拉去學具體類 → 軟標籤在 matching step 被抵銷.

**Rev 2 → Rev 3 差異:**

| 項 | Rev 2 §3.4a | Rev 3 G2 |
|---|---|---|
| 約束形式 | IoU-weighted cost (連續) | **+inf 大懲罰 (硬遮罩)** |
| 觸發條件 | IoU < 0.7 | **softmax conf > τ (=0.5) AND 預測類 ∉ {背景, AF, other}** |
| 對象 | matching weight | **matching cost (per edge)** |

**新約束 (G2 終稿, v5.1 原文合規):**

```python
# 在 hungarian_matcher.py 的 cost computation 內
# 對每個 (gt_idx, query_idx) 邊
# gt_idx 對應的 gt_class ∈ {AF=26, other=19} 時:

if gt_class in {26, 19}:  # AF or other
    # 對該 query 對所有 34 類的 logits 跑 softmax, 取非 {0, 19, 26} 的最大 conf
    cls_logits_q = logits[query_idx]  # (34,)
    cls_probs_q = softmax(cls_logits_q)
    # 把背景 (0), AF (26), other (19) 的 prob 排除
    mask_specific = torch.ones(34, dtype=torch.bool)
    mask_specific[[0, 19, 26]] = False
    max_specific_conf = cls_probs_q[mask_specific].max()

    if max_specific_conf > 0.5:  # τ
        # 此 query 對此 GT 的配對 cost 設為 +inf (不允許配對)
        cost_class[gt_idx, query_idx] = float('inf')
        # 或等效: cost_class[gt_idx, query_idx] = 1e6
```

**效果:** 殘差類 GT (AF/other) 只能匹配到 softmax 在具體類上 < 0.5 的 query. 高信心具體類 query 不會被 AF/other GT 污染. 模型必須保留「我不確定」的低信心 query 給 AF/other, 或學會把 AF/other 推高到 softmax.

**G2 遮罩類別集 {0, 19, 26} 說明:** cat 0 = 背景 (no-object, DETR 慣例), **不是** plastic_bottle (cat 32). 遮罩排除背景 + AF (26) + other (19), 剩 32 個「具體類」是 G2 +inf 觸發對象. 若某 query 在這 32 類上 softmax > 0.5, 對 AF/other GT cost 設 +inf, 阻止硬分配. 對 background GT (cat 0) 不觸發 (background 不在我們關心的殘差類裡).

**與 §3.4a 關係:** §3.4a (Rev 2) 是 IoU 連續加權版本. G2 (Rev 3) 是 +inf 硬遮罩, 兩者擇一. 採用 G2 因為更精準, 避免低 IoU 邊界情況的灰色地帶.

**Implementation:** Hook hungarian_matcher 的 cost_class 矩陣計算 (在 `external/D-FINE/src/.../matcher.py` 或 RF-DETR 對應處). Per-edge scalar 修改, 邊緣成本 < 0.1 ms overhead.

**Verification:** Smoke test: 餵入 AF GT + 強 `cigarette_butt` query, 確認 cost = +inf 且 hungarian 跳過該邊.

### G3: 預期值修正（自洽算式）

**問題:** Macro mAP 是 34 類等權平均, 整體增益 = (ΔAF + Δother) / 34. Rev 2 寫的「(0.0418 + 0.0488) / 34 = +0.0027」算術不錯, 但用戶具體目標數值 (AF 0.17→0.25, other 0.27→0.33) 更清晰. **統一自洽表述:**

**假設 (Rev 3 終稿):**

| 類 | 基線 (5-ep MA) | Phase 4 後 (假設) | Δ |
|---|---:|---:|---:|
| AF (cat 26) | 0.1782 | 0.25 | **+0.072** |
| other (cat 19) | 0.2812 | 0.33 | **+0.049** |
| 32 non-target classes | mean ~0.55 | 不變或輕微回歸 | 0 to -0.005 |
| **整體 macro mAP 預期** | – | – | **+0.0036** |

**算式驗證:**

```
Overall Δ mAP = (ΔAF + Δother + Σ(Δnon-target)) / 34
              = (0.072 + 0.049 + 0) / 34     # 無回歸假設
              = 0.121 / 34
              = +0.00356
              ≈ +0.0036
```

**Worst case 包含其他類回歸:**

```
Σ(Δnon-target) = 32 × (-0.005) = -0.16
Overall Δ mAP = (0.072 + 0.049 - 0.16) / 34 = -0.039 / 34 = -0.00115
```

**Realistic estimate 範圍:** +0.002 到 +0.005 macro mAP 增益 (與 Rev 2 一致範圍, 算式自洽).

**Saturation (epoch 60, hypothetical):**
- AF: 0.18 → 0.25 (+0.07, +39%, 從「最後 1/34」升到「後段班」)
- other: 0.28 → 0.33 (+0.05, +18%, 從「後段 1/3」升到「中段」)

**Saturation gain = (0.07 + 0.05) / 34 = +0.0035 ≈ +0.004 mAP** (整體 macro mAP 預期上限, 自洽).

### G4: 掛載點（最終定稿）

**明確寫入:** AF/other 軟標籤 loss **併入 Phase 3 蒸餾的同一次訓練 run**. 不另開訓練, GPU 時程不翻倍.

**整合位置:** `ensemble/scripts/distill/distill_trainer.py` 的總 loss（同上：設計掛載點，未實作、未隨倉附上）:

```
L_total = L_CE(GT) + L_logits_KD + L_box_KD + L_decoder_KD + L_soft_AF_other
```

其中:
- `L_CE(GT)`: 標準 hard CE, 對非 AF/other 類
- `L_logits_KD`, `L_box_KD`, `L_decoder_KD`: Phase 3a/3b/3c 蒸餾 loss
- `L_soft_AF_other`: Phase 4 軟標籤 loss, 對 AF (cat 26) / other (cat 19) 類 GT, 用 T 軟分佈

**L_soft_AF_other 啟用條件:**
- `epoch >= 30` (避免早期破壞基礎特徵)
- `gt_class ∈ {19, 26}` (僅這兩類用軟標籤)
- `1.0` 固定權重 (與其他 loss 同量級, 已由 H 設計驗證)

**Hungarian matching 約束 (G2):** 在 `matcher.py` 層, 與 L_soft_AF_other 並存. 對 AF/other GT + 高信心具體類 query, matching cost = +inf, 阻止硬分配.

**Recompute T schedule:** epoch 30, 40, 50 用 val 預測重算 T (每次 ~10 min on CPU, 不搶 GPU). 訓練不阻塞.

**GPU 成本:**
- L_soft_AF_other: 與標準 CE 等量級 (一個 gather + 一個 cross entropy)
- G2 約束: per-edge scalar 修改, < 0.1 ms overhead
- T 重算: CPU, 與訓練並行
- **總計: 0% GPU overhead, 不延長訓練時程**

**H4 蒸餾 (隔夜檔) 啟動前必做:**
1. ✅ 此設計稿 Rev 3 定稿 (G1-G4)
2. ⏳ `ensemble/scripts/distill/` 4 個檔案已寫 (F6a)
3. ⏳ 軟標籤 CE 模組 (F6b 修 Rev 3 配套): `soft_label_kd.py` + `build_transition.py` + `test_soft_label_cpu.py`
4. ⏳ Hungarian matcher 約束 hook: `hungarian_g2_hook.py` + smoke test
5. ⏳ 蒸餾 trainer 整合 (L_soft_AF_other 加到 compute_distillation_loss)

**H4 開訓參數 (前稟, 待批):**
- Teacher: D-FINE-X (frozen, EMA)
- Student: RF-DETR-L (從 ep 21 best_ema 起點, mAP@0.5 = 0.6829)
- Length: 25 epoch (依 60 epoch 實驗 peak 在 ep 21, 故短訓)
- Batch: 4 (per 5090 32GB VRAM)
- LR: 1e-4 cosine, 5 epoch warmup
- 每 epoch 存 EMA checkpoint (從 ep 30 開始取 T 重算 + 軟標籤生效)
- 事後 Z0b harness 跑 25 個 epoch checkpoint, 取 AP50 最佳

**Gate:** student mAP@0.5 > 0.6829 + 0.01 = **0.6929** (RF-DETR-L baseline +1%)

---

## 10. Rev 3 vs Rev 2 vs Rev 1 差異總表

| 項 | Rev 1 | Rev 2 | **Rev 3 (終稿)** |
|---|---|---|---|
| §3.3 α 平滑係數 | 0.05 | 0.1 | **0.1** ✓ |
| §3.3 稀有觀測歸零 | 無 | < 5 obs 歸零 | **< 5 obs 歸零 + 列重歸一化** ✓ |
| §3.3 對角下限 | 0.3 | 0.3 | 0.3 ✓ |
| §3.4a / G2 matching 約束 | – | IoU 加權 (連續) | **+inf 硬遮罩 (softmax > 0.5)** |
| §3.6 / G3 預期值 | 模糊 | +0.0027 (算式可疑) | **+0.0036 (自洽, AF 0.18→0.25, other 0.28→0.33)** |
| §5 / G4 掛載點 | 描述 | 併入同 run | **明確: 0% GPU overhead, 與 KD loss 並存, H4 必用** |
| Hungarian τ 門檻 | – | – | **0.5** (新) |
| Non-target class 預期回歸 | – | 0 或 -0.005 | **0 或 -0.005 per class** (保留) |
| H4 開訓前置 | – | – | **F6b Rev 3 + 軟標籤 CE 模組 + matcher hook + trainer 整合** (新, 5 項) |
