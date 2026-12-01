# Phase 3: Distillation Design Document

**Version:** v1.0 — 2026-08-20  
**Status:** DESIGN DRAFT, PENDING USER APPROVAL  
**Scope:** Only student models A (RF-DETR-L) and C (ECDet-X). Teacher B (D-FINE-X) is frozen.

---

## 1. Background

### 1.1 v5.1 Phase 3 Specification

Per `marine_debris_model_v5.1.md` Section 8 (Phase 3: 蒸餾)——該規格書屬非公開素材、未隨倉附上，本倉蒸餾分支的結論以本檔為準：

> Step-wise addition of D-FINE-X logits KD → box KD → decoder feature KD → C-RADIOv4-H multi-scale feature KD. Each loss enabled with ramp-up weights in config, reproducible. B (D-FINE-X) is itself the Teacher and is not distilled. Only students A and C participate.

This document defines the full distillation strategy for Phase 3a–3d.

### 1.2 Why Distillation?

Current best ensemble result: **WBF(D-FINE + ECDet, 1:1, iou=0.85, avg) = 0.7568 mAP@0.5**.

Individual model baselines:

| Model | mAP@0.5 | Role |
|-------|---------|------|
| D-FINE-X | 0.7219 | Teacher (also Ensemble member) |
| ECDet-X | 0.7091 | Strongest single腿, also Student |
| RF-DETR-L | 0.6282 | Weakest single腿, needs largest gain |

RF-DETR-L trails by **-0.094 vs D-FINE** and **-0.081 vs ECDet**. Its weaker performance stems from:
- DINOv2 ViT backbone (not fine-tuned for marine debris domain as much as HGNetv2/ECViT)
- Fewer pre-training epochs on Objects365 compared to B/C's O365→COCO path
- Z3 retrain achieved val mAP@0.5-0.95 = 0.5321 at epoch 12 (early stop epoch 32) — modest convergence

Distillation transfers D-FINE-X's stronger detection signal to students A and C, expected to yield **+0.01~+0.03 mAP@0.5** improvement per student. The goal is not just individual gains but a stronger downstream ensemble (all three models distilling together may push WBF past 0.76).

### 1.3 License Compliance

All three models are Apache 2.0 (D-FINE, ECDet, RF-DETR-L). AWS rules (Section 4.1) allow 蒸餾 with open-source teacher. C-RADIOv4-H carries NVIDIA Open Model License — it is **frozen only**, never enters student weights.

### 1.4 Constraint

Z3 training (RF-DETR-L v3 retrain) is currently active on GPU. **No new GPU operations until Z3 completes.** This document is pure planning; execution requires user approval after Z3 finishes.

---

## 2. Architecture

### 2.1 Teacher: D-FINE-X (Frozen)

| Property | Value |
|----------|-------|
| Backbone | HGNetv2-B5 (CNN) |
| Pre-trained | Objects365→COCO (`output_o365/checkpoint_best_ema.pth`) |
| Queries | 300 (standard DETR-style postprocessor) |
| Output | boxes: [N, 4] (cx,cy,w,h), logits: [N, 34] classes |
| Input resolution | 960×960 |
| Gradient | Frozen (requires_grad=False, no forward pass computes grad) |
| Estimated VRAM | ~12 GB additional when frozen on same GPU |

D-FINE-X uses standard deformable transformer decoder with hierarchical feature inputs from HGNetv2 stages. Decoder produces 300 object queries, each with class-agnostic box and 34-class logits.

### 2.2 Student A: RF-DETR-L

| Property | Value |
|----------|-------|
| Framework | LWDETR-compatible (roboflow/rf-detr) |
| Backbone | DINOv2-ViT-Large (ViT-based, ~1.1B params total) |
| Queries | 300 |
| hidden_dim | 256 |
| Decoder layers | 6 |
| Input resolution | 960×960 (finetuned from 704 native) |
| Checkpoint | `rf-detr-large.pth`, pin `rfdetr==1.9.3` |
| Package license | Apache 2.0 |

Key detail: RF-DETR is built on the LWDETR codebase with DINOv2 backbone. The DINOv2 encoder is frozen by default (as per original setup); during distillation we unfreeze it but keep it relatively stable via small learning rate (1e-6 vs 1e-4 for head).

### 2.3 Student C: ECDet-X

| Property | Value |
|----------|-------|
| Framework | LWDETR-compatible (EdgeCrafter / Objects365版) |
| Backbone | ECViT (hybrid CNN-ViT, ~50M total params) |
| Queries | 300 |
| hidden_dim | 256 |
| Decoder layers | 6 |
| Input resolution | 960×960 |
| Checkpoint | `ecdet_x_o3652coco.pth` |
| Package license | Apache 2.0 |

### 2.4 Heterogeneous Challenge Summary

The three models share query count (300) and hidden_dim (256) at the detection head level, but differ fundamentally in:
- **Encoder architecture:** CNN (HGNetv2-B5) vs ViT (DINOv2) vs Hybrid (ECViT)
- **Decoder internal structure:** Layer normalization placement, FFN dimensions
- **Feature map scales:** Different number of decoder levels outputting intermediate features
- **Pre-training domain:** All from Objects365, but different augmentation strategies

For Phase 3a–3b (logits + box), these differences are irrelevant — matching operates at the output level. For Phase 3c–3d (feature-level KD), alignment layers are needed.

---

## 3. Distillation Strategy

### 3.1 Phase 3a — Logits KD (Highest priority, easiest)

Transfer classification knowledge from teacher to students.

**Mechanism:**
1. Forward teacher and student on same batch
2. Hungarian matching between teacher predictions and student predictions (assignment cost = -teacher_logits[matched_classes])
3. Soften teacher logits with temperature T=4: `soft_teacher = softmax(teacher_logits / T)`
4. KL divergence between student soft logits and teacher soft logits
5. Standard cross-entropy on hard labels (student's own GT) runs in parallel

**Loss formula:**
```
L_logits = (T^2 / N) * sum(KL(softmax(z_t/T) || softmax(z_s/T))) + L_CE(student, GT)
```

Where `z_t` = teacher logits (N, 34), `z_s` = student logits (N, 34), T=4, N = number of matched queries.

**Loss weight schedule:**

| Epoch | Weight | Notes |
|-------|--------|-------|
| 0–5   | 0.5    | Gentle start, let student learn baseline |
| 5–15  | 1.0    | Ramp up linearly |
| 15–30 | 2.0    | Stronger transfer |
| 30+   | 3.0    | Peak transfer near end |

**Implementation note:** Use standard Hungarian matcher from `hungarian_matcher.py` already in project (from DETR/WBF harness). Matched pairs are 1-to-1 by min-cost assignment. Unmatched student queries get zero-gradient loss.

**Expected gain:** +0.01~+0.02 mAP@0.5 on weakest student (RF-DETR-L).

---

### 3.2 Phase 3b — Box KD

Transfer bounding box regression knowledge.

**Mechanism:**
After Hungarian matching aligns teacher and student predictions:

1. Extract matched box coordinates (cx, cy, w, h) from both
2. Compute two losses:
   - **L1 loss:** `||box_t - box_s||_1`
   - **GIoU loss:** `1 - GIoU(box_t, box_s)`

**Loss formula:**
```
L_box = alpha * L1(box_t, box_s) + beta * GIoU_loss(box_t, box_s)
```

Default: alpha=1.0, beta=2.0 (GIoU weighted higher for spatial awareness).

**Loss weight schedule:**

| Epoch | Box Weight |
|-------|------------|
| 0–5   | 0.0        | Disabled initially (let classification converge first) |
| 5–15  | 0.5        | Introductory |
| 15–30 | 1.0        | Moderate |
| 30+   | 1.5        | Peak |

**Implementation note:** Box format must be normalized consistently (cx,cy,w,h) before computing losses. Apply log transform on width/height to prevent negative predictions.

---

### 3.3 Phase 3c — Decoder Feature KD (Advanced, heterogeneous challenge)

Transfer intermediate decoder representations. This is where architectural heterogeneity matters.

#### 3c.1 Spatial Dimension Analysis

##### Feature Map Spatial Sizes (960 Input)

| Model | Backbone | Downsampling sequence | Feature map scales |
|-------|----------|----------------------|-------------------|
| D-FINE-X (Teacher) | HGNetv2-B5 (CNN) | 2, 2, 2, 2 | 480, 240, 120, 60, 30 |
| RF-DETR-L (Student A) | DINOv2-ViT-L (ViT) | ~patch 14 + attn pooling | → 60, 30 (at 16x / 32x stages) |
| ECDet-X (Student C) | ECViT (Hybrid CNN-ViT) | ~same LWDETR path | → 60, 30 (at 16x / 32x stages) |

**Conclusion:** At 960×960 input, all three models produce **matching spatial dimensions** on their decoder feature maps (e.g., 60×60 for the 16× downsampled stage). No spatial interpolation is needed under normal operation.

##### Channel Mismatch

| Model | hidden_dim |
|-------|------------|
| D-FINE-X | 384 (dfine_hgnetv2_x config) |
| RF-DETR-L | 256 |
| ECDet-X | 256 |

**Mismatch detected:** 384 vs 256 channels. Must use linear projection:

```python
# Teacher feature: (B, H, W, 384) -> permute -> (B, 384, H, W)
# Student feature: (B, H, W, 256) -> permute -> (B, 256, H, W)
# Projection: 256 -> 384 (trainable linear layer on student side only)
projection = nn.Linear(in_features=student_dim, out_features=teacher_dim)  # 256 -> 384
```

This projection is trainable and added during distillation setup only. It does not exist at inference time.

##### Decoder Layer Mismatch

| Model | Decoder layers |
|-------|---------------|
| D-FINE-X | 6 |
| RF-DETR-L | 6 |
| ECDet-X | 6 |

With defaults aligned at 6 layers, direct per-layer MSE works without additional adapters. If any future variant uses fewer layers, the fallback is:

- **Option A (Recommended):** Use only the shared layer count — align on the last K layers (`layers[-K:]`) from both teacher and student. Zero extra params.
- **Option B:** Train adapter layers on the student to bridge the gap. Adds complexity, marginal benefit expected.

##### Implementation Pseudocode

```python
def decoder_feature_kd_loss(
    student_features: List[torch.Tensor],
    teacher_features: List[torch.Tensor],
    projection: nn.Linear,
    layer_idx: int = -1,
) -> torch.Tensor:
    """MSE loss on aligned decoder layer features."""
    s_feat = student_features[layer_idx]  # (B, 300, 256)
    t_feat = teacher_features[layer_idx].detach()  # (B, 300, 384)

    # Project: student dim -> teacher dim
    s_proj = projection(s_feat)  # (B, 300, 384)

    # Direct query-level MSE (LWDETR outputs [B, N, D])
    return F.mse_loss(s_proj, t_feat)
```

Note: LWDETR-style decoders produce query-based features `[B, 300, D]`, not grid features `[B, D, H, W]`. MSE operates directly over query dimensions.

##### Fallback: Spatial Interpolation (Rare)

If two models differ in effective stride (e.g., one backbone has stride 16, another stride 32 at a given stage), apply bilinear resize before MSE:

```python
s_feat_resized = F.interpolate(
    s_feat.permute(0, 3, 1, 2),  # (B, D, H, W)
    size=t_feat.shape[-2:],       # target (H_t, W_t)
    mode='bilinear',
    align_corners=False,
)
```

Unlikely across our three models at 960 input but included for robustness.

#### 3c.2 Training Priority Order

Students trained sequentially (not simultaneously). Prioritization:

| Rank | Student | Baseline mAP@0.5 | Target mAP@0.5 | Gap to Close |
|------|---------|------------------|----------------|-------------|
| 1 | RF-DETR-L | 0.6282 | >= 0.6500 | +0.0218 |
| 2 | ECDet-X | 0.7091 | >= 0.7200 | +0.0109 |

**Do NOT train D-FINE-X via distillation.** Same architecture as teacher makes distillation redundant. Only students A and C participate.

Rationale:
1. **RF-DETR-L first** — largest gap, benefits most from teacher signal
2. **ECDet-X second** — smaller gap, already near teacher performance
3. Sequential training avoids GPU memory contention and simplifies per-student debugging

**Mechanism:**
1. Extract decoder hidden states from both teacher and student at each layer (typically 6 layers)
2. For each layer k: `h_t[k]` (teacher, shape [batch, 300, 384]), `h_s[k]` (student, shape [batch, 300, 256])
3. Project student to teacher dim if mismatch, then MSE
4. Sum MSE across aligned layers

**Loss formula:**
```
L_decoder = (1/K) * sum_k(MSE(Projector_k(h_s[k]), h_t[k]))
```

K = number of decoder layers (6 with defaults). Projector_k is `nn.Linear(student_dim, teacher_dim)` if dims differ, identity otherwise.

**Loss weight schedule:**

| Epoch | Decoder KD Weight |
|-------|-------------------|
| 0–15  | 0.0               | Disabled until logits+box stabilize |
| 15–30 | 0.5               | Introduction |
| 30+   | 1.0               | Peak |

**Challenges:**
- D-FINE's deformable decoder outputs sparse attention patterns vs RF-DETR/ECDet's standard attention — intermediate features may not be directly comparable even at same dimension
- May need to freeze early decoder layers' feature alignment and only train late-layer projections
- Empirical test recommended: run a short 5-epoch ablation with only decoder feature KD, check convergence

---

### 3.4 Phase 3d — C-RADIO Feature KD (v5.1 spec, highest risk)

Transfer semantic feature representations from C-RADIOv4-H foundation model.

**Mechanism:**
1. Freeze C-RADIOv4-H (651.6M params, NVIDIA Open Model License)
2. Forward input image through C-RADIO to extract multi-scale feature maps (typical: stages at 1/4, 1/8, 1/16, 1/32 resolution)
3. Extract corresponding feature maps from student detector backbone at same spatial scales
4. Align dimensions via bottleneck layers, compute MSE or cosine similarity loss between C-RADIO features and student features at each scale

**Loss formula:**
```
L_CRADIO = (1/S) * sum_s(CosineEmbeddingLoss(feature_t[s], feature_s[s], margin=0.0))
```

S = number of aligned scales (typically 4).

**Challenges:**
- C-RADIOv4-H is ~5GB download, not currently in cache
- C-RADIO is designed for generic visual representation, not necessarily optimal for marine debris
- The incremental gain is likely marginal (<0.005 mAP@0.5) given that stage 3a–3c already cover the primary knowledge transfer channels
- Requires significant engineering effort to integrate into existing training loop
- Adds ~3-4 GB additional VRAM for frozen C-RADIO

**Recommendation:** Defer to post-approval decision. If total distillation budget allows this as an optional add-on. Otherwise, skip — the ROI is questionable.

---

## 4. Heterogeneous Query Alignment

When matching teacher and student predictions for KD losses, the Hungarian matching algorithm needs a consistent cost function despite architectural differences.

### 4.1 Option A — Per-batch Hungarian Matching (Standard)

Use standard bipartite matching with combined cost:
```
cost(i,j) = -teacher_logits[j, cat_i] + lambda * L1(box_t[i], box_s[j])
```
- Pros: Standard, well-tested, used in DETR distillation papers
- Cons: Cost surface differs between teacher/student families

### 4.2 Option B — IoU-Based Matching (Recommended)

Match queries by prediction-box overlap with teacher GT:
```
match(s_j, t_i) iff IoU(box_s_j, GT_parent) >= 0.5 AND IoU(box_t_i, GT_parent) >= 0.5
```
Then pair queries at the same GT object by max IoU.

- Pros: Ground-truth anchored, invariant to model architecture differences
- Cons: Only matches queries that exceed IoU threshold; sparse matching for low-confidence predictions
- **This is essentially what our existing WBF harness already does** for identity preservation tests (Section Q3: iou_thr >= 0.90 identity)

### 4.3 Option C — Training Alignment Network

Train a small network that learns to map student query embeddings to teacher query embeddings space.

- Pros: Most flexible, adapts to any architecture difference
- Cons: Extra hyperparameters, extra training time, complex debugging
- Not recommended for Phase 3; save for future experiments

### 4.4 Recommendation

**Option B (GT-anchored IoU matching)** for Phase 3a–3b. It leverages existing harness infrastructure and avoids learning a new alignment policy. Switch to Option A if Option B proves too sparse.

---

## 5. Loss Weight Ramp-Up Schedule

Full combined loss schedule across all phases:

| Epoch Range | CE Loss | Logits KD (3a) | Box KD (3b) | Decoder KD (3c) | CRADIO KD (3d) | Total |
|-------------|---------|----------------|-------------|-----------------|-----------------|-------|
| 0–5         | 1.0     | 0.5            | 0.0         | 0.0             | 0.0             | 1.5   |
| 5–15        | 1.0     | 1.0            | 0.5         | 0.0             | 0.0             | 2.5   |
| 15–30       | 1.0     | 2.0            | 1.0         | 0.5             | 0.0             | 4.5   |
| 30+         | 1.0     | 3.0            | 1.5         | 1.0             | 0.0*            | 6.5   |

*Phase 3d (C-RADIO) defaults to disabled unless approved separately.

**Learning rates:**
- Teacher: frozen (lr=0)
- Student backbone: lr=1e-4 (default AdamW)
- Student head + KD projection layers: lr=1e-3 (10x base for faster adaptation)
- DINOv2 student encoder (if unfrozen): lr=1e-6 (minimal perturbation)

**Optimizer:** AdamW, weight_decay=1e-4, AMP enabled (bf16 preferred on RTX 5090).

---

## 6. Expected Training Time

Assumptions: 60 epochs, batch_size=6, gradient_accumulation=4 (effective_batch=24), single RTX 5090.

### 6.1 Baseline (Student-only training, no teacher)

Already measured approximately from Z3 run:
- RF-DETR-L: ~2-3 min/epoch (smaller effective model due to DINOv2 optimization)
- ECDet-X: ~3-4 min/epoch

### 6.2 With Teacher Forward Pass

Adding frozen D-FINE-X forward pass:
- Extra ~1.5 min/epoch for teacher inference (no backward, still memory-bound)
- Combined with student forward + KD loss computation: ~2x normal cost

### 6.3 Estimated Totals

| Student | Ep 1-5 (CE+KD_logits) | Ep 6-15 (CE+KD_logits+box) | Ep 16-30 (+decoder) | Ep 31-60 | Grand Total |
|---------|----------------------|---------------------------|---------------------|----------|-------------|
| RF-DETR-L | 60 min (5 ep x 12min) | 100 min (10 ep x 10min) | 225 min (15 ep x 15min) | 450 min (30 ep x 15min) | ~6-7 hr |
| ECDet-X   | 60 min (5 ep x 12min) | 110 min (10 ep x 11min) | 240 min (15 ep x 16min) | 480 min (30 ep x 16min) | ~7-8 hr |

Per-student total: **6-8 hours for 60 epochs.** Sequential training of both students: **13-15 hours total.**

Note: These are estimates. Actual time depends on gradient accumulation overhead and teacher memory pressure.

---

## 7. Acceptance Criteria

### 7.1 Minimum Thresholds (per student)

| Student | Baseline mAP@0.5 | Required Distilled mAP@0.5 | Required Gain |
|---------|------------------|---------------------------|---------------|
| RF-DETR-L | 0.6282 | >= 0.6500 | +0.0218 |
| ECDet-X   | 0.7091 | >= 0.7200 | +0.0109 |

### 7.2 Pass Conditions

- **PASS:** Both students meet their thresholds
- **CONDITIONAL PASS:** One student meets threshold, other within 0.5% of threshold (acceptable marginal improvement)
- **FAIL:** Both students below baseline (distillation harmfully destabilized training)
- **PARTIAL FAIL:** One student improves, other degrades >0.5%

### 7.3 Ensemble-Level Target

If both students improve, the downstream 3-source WBF target:
- Current 2-source best: 0.7568
- Target with 3 distillable sources: **>= 0.7600** (same or better than current best)

---

## 8. Risks

| Risk | Severity | Mitigation |
|------|----------|------------|
| Heterogeneous query alignment fails to converge | HIGH | Fall back to logits+box only (3a+3b), skip 3c |
| Frozen teacher consumes ~5GB extra VRAM, OOM on 32GB card | MEDIUM | Train student and teacher on separate GPUs if available; or reduce student batch_size to 4 |
| Training time increases 2-3x, exceeding deadline | MEDIUM | Limit to 40 epochs if needed; use early stopping monitoring ensemble metric, not student val alone |
| KD destabilizes student (loss spikes, NaN gradients) | HIGH | Gradient clipping (max_norm=1.0), warmup for KD weights, lower student lr |
| C-RADIO integration complexity delays delivery | LOW (deferred) | Mark 3d as optional; implement only if timeline permits |
| Students memorize teacher without genuine improvement | LOW | Monitor both teacher-kd loss AND task-specific val mAP independently |

---

## 9. Open Questions

### 9.1 Teacher Size: D-FINE-X or D-FINE-L?

D-FINE-X is larger (HGNetv2-B5 backbone) and potentially provides stronger signals, but its checkpoint may not yet be finalized. D-FINE-L (HGNetv2-B4) is smaller and may have an available checkpoint sooner.

**Decision needed:** Which D-FINE variant serves as the actual teacher? X for maximum signal, L for availability.

### 9.2 Is C-RADIO Worth It?

C-RADIOv4-H adds:
- ~5GB download + ~3GB VRAM
- Estimated marginal gain: <0.005 mAP@0.5
- Significant integration complexity

**Recommendation:** Skip unless distillation converges cleanly and there's remaining budget. The primary KD channels (logits + box + decoder features) should capture most of the useful signal.

### 9.3 Does Distillation Need Pseudo-Labeling (Phase 5)?

Phase 3 distillation and Phase 5 pseudo-labeling are orthogonal:
- Phase 3 transfers knowledge from teacher to student
- Phase 5 expands training data with self-generated labels

They can operate independently. However, combining them (pseudo-labeled images + teacher-guided KD) could amplify gains.

**Decision needed:** Run Phase 3 standalone first, evaluate, then decide on Phase 5 integration.

### 9.4 Additional Open Items

- Should students be trained sequentially or attempt alternating batches (one step student, one step teacher)? Alternating doubles training time and adds scheduling complexity; recommend sequential.
- EMA weighting for distilled checkpoints: should we use a higher EMA decay (0.999+) since distilled models tend to be smoother?
- How to handle AF/Others classes in KD? Suggestion: exclude ambiguous residual classes from KL divergence (they contribute noise, not signal).

---

## 10. Status

```
Status: DESIGN DRAFT, PENDING USER APPROVAL
Do not start training until approved.

Blocked on:
  [ ] Z3 RF-DETR-L v3 retrain completes (currently RUNNING on balyzkjux)
  [ ] User review of this design document
  [ ] Decision on D-FINE-X vs D-FINE-L as teacher
  [ ] Go/no-go decision on C-RADIO phase 3d inclusion
  [ ] GPU resource confirmation (single 5090 vs dual-GPU)
```

---

## 11. Confirmations & To-Dos

### Confirmed Decisions

| Item | Decision | Notes |
|------|----------|-------|
| GT-anchored IoU matching (Option B) | Approved | Leverages existing WBF harness infrastructure |
| Temperature T=4 | Approved | Standard for KD soft-target distillation |
| Ramp-up schedule | Approved | All phases use graduated weight increase |
| Decoder feature KD — spatial dim | Matched | 960 input → 60x60 feature maps consistent across all models |
| Decoder feature KD — channel dim | Linear projection | Teacher 384 vs Student 256; `nn.Linear(256, 384)` on student side |
| Decoder feature KD — layer count | Aligned at 6 layers | Defaults match; fallback to last K layers if variant changes |
| Training priority order | RF-DETR-L first, ECDet-X second | Largest gap gets first shot at teacher signal |
| D-FINE-X distillation | Skipped | Same architecture as teacher = redundant |

### Pending Actions

**For user:**
- After Z3 v3 retrain completes, confirm whether additional RF-DETR-L distillation is warranted
- Evaluate whether D-FINE-X needs preliminary self-training before becoming a stable teacher

**Implementation team (post-approval):**
- Verify D-FINE hidden_dim in actual config (384 assumption from dfine_hgnetv2_x naming convention)
- Build minimal prototype: single-layer decoder feature KD with projection, 5-epoch sanity run
- Monitor convergence before rolling out full ramp-up schedule

---

## Appendix A: Reference Data Sources

- `marine_debris_model_v5.1.md`（內部設計規格，未隨倉附上）— Full v5.1 specification, Phase 3 definition
- `docs/ENSEMBLE.md` — Current ensemble results, RF-DETR-L baseline evaluation (Z0), 3-source WBF failure (Z2)
- `ensemble/outputs/z0_eval/z0_rfdetr_l_eval.json` — RF-DETR-L detailed metrics
- `ensemble/outputs/z2_3src/z2_results.json` — 3-source WBF comparison
- External licenses verified 2026-08-18: D-FINE (Apache 2.0), ECDet (Apache 2.0), RF-DETR (Apache 2.0), C-RADIOv4-H (NVIDIA Open Model License)

## Appendix B: Terminology

| Term | Definition |
|------|------------|
| KD | Knowledge Distillation |
| HWBDF | Heterogeneous Weak-Branch Diffusion Fusion (internal term for 3-family WBF) |
| CE | Cross-Entropy (hard label loss) |
| GIoU | Generalized Intersection-over-Union |
| TTA | Test-Time Augmentation |
| WBF | Weighted Boxes Fusion |
| SAHI | Slicing Aided Hyper Inference |
| CWV | Certified Warm Validation (internal validation metric) |
| EMA | Exponential Moving Average (checkpoint smoothing) |
| CF | Confidence Filter (pseudo-label thresholding) |
| AP | Average Precision |
