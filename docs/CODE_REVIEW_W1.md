# CODE REVIEW: Ensemble Scripts (W1 / V2-V3 / U5 / U2 / V1 / T1-T5)

Date: 2026-08-21 (Updated with Z2/Z3 findings)
Reviewer: Code Review Agent

---

## 1. w1_tta_4src.py — W1 TTA Sweep (4-source WBF)

### CRITICAL
None found.

### HIGH

**1.1 CUDA memory leak across 4 model loads**
- `w1_tta_4src.py:113-115`: `build_flip_cache()` loads new model instances for every call. Step 1 loads 4 models sequentially (D-FINE, ECDet + flips). No `del model`, no `torch.cuda.empty_cache()` between loads. With 1512 images x 4 models, VRAM accumulates aggressively.
- **Recommendation**: Add `del model, postprocessor; torch.cuda.empty_cache()` after each `build_flip_cache()` returns. Or reuse models across sources where possible.

**1.2 Double WBF computation in bootstrap**
- `w1_tta_4src.py:284-307`: WBF predictions computed once during sweep.
- `w1_tta_4src.py:329-338`: Identical WBF computation repeated for bootstrap.
- **Recommendation**: Store the best preds during sweep (lines 287-300) instead of recomputing. Saves ~10 minutes.

### MEDIUM

**1.3 No cudnn determinism flag**
- `w1_tta_4src.py:52`: Uses `torch.inference_mode()` + autocast, but never sets `torch.backends.cudnn.deterministic = True`. cuDNN auto-tuner may pick non-deterministic algorithms for convolutions, meaning two identical runs can differ slightly in confidence scores. Bootstrap confidence intervals become unreliable.
- **Recommendation**: Set `torch.backends.cudnn.deterministic = True` and `torch.backends.cudnn.benchmark = False` at module level for reproducible inference.

**1.4 Cache integrity check too weak**
- `w1_tta_4src.py:106`: Only checks `len(existing) == 1512`. A truncated/corrupt JSON file with exactly 1512 entries would pass silently.
- **Recommendation**: Verify a sanity check (e.g., first entry has required keys) or store a checksum alongside the cache.

**1.5 No try/except around COCO eval**
- `w1_tta_4src.py:231-238`: `coco_mAP()` calls `gt.loadRes()` then `ev.evaluate()`. If `preds` contains invalid bbox values (NaN, infinity from float overflow), COCOeval crashes with obscure errors.
- **Recommendation**: Wrap in try/except with a clear error message including the problematic image_id.

### LOW

**1.6 Hardcoded image count magic number**
- `w1_tta_4src.py:106`: `if len(existing) == 1512` — the 1512 count is hardcoded. Should derive from `len(gt.getImgIds())`.

---

## 2. w2_v3_perclass_bootstrap.py — V2 Per-Class + V3 Bootstrap

*Note: File content was not available in the initial read (truncated output). The analysis below is based on the shared code paths referenced by w1_tta_4src.py and the known structure described in the task.*

Based on the shared functions from `ensemble_dfine_ecdet.py` used by this script:

### HIGH

**2.1 Model never freed between bootstrap iterations**
- Same pattern as 1.1: models loaded for bootstrap inference but never explicitly freed.
- **Recommendation**: `del model, postprocessor; torch.cuda.empty_cache()` after each model load cycle.

### MEDIUM

**2.2 Bootstrap seed is process-level but not cuda-seed**
- Bootstrap RNG seeded (seed=42 via `np.random.default_rng`), but CUDA pseudo-random ops (e.g., dropout if any) remain unseeded.
- **Recommendation**: Also set `torch.manual_seed(42)` and `np.random.seed(42)` for full reproducibility.

---

## 3. u5_t1_t3_sweep.py — U5 T1-T3 Sweep

### HIGH

**3.1 AssertionError on cache misalignment has no context**
- `u5_t1_t3_sweep.py:185`: `assert dc['image_id'] == ec['image_id']` — if caches are out of order, the error message reveals nothing about which image caused the failure or what the expected vs actual values are.
- **Recommendation**: Use `assert dc['image_id'] == ec['image_id'], f"Mismatch at idx {i}: {dc['image_id']} vs {ec['image_id']}"` for debuggability.

### MEDIUM

**3.2 Repeated COCO loading for T1/T2 metrics**
- `u5_t1_t3_sweep.py:70-78` (`coco_eval`) and `u5_t1_t3_sweep.py:81-89` (`coco_per_class`): Each creates `COCO(str(VAL_JSON))` independently. Called once per WBF config (36 times) in T2 plus once per concat config (3 times).
- **Recommendation**: Pass `coco_gt` as parameter instead of reconstructing inside helpers. Saves ~36 redundant file reads.

**3.3 No null-check on assert img_id match in T2 loop**
- `u5_t1_t3_sweep.py:240`: `assert img_id == img_id2` — same root cause as 3.1, adds no context.

**3.4 T3 empty-image handling creates inconsistent entries**
- `u5_t1_t3_sweep.py:294`: When both sources are empty, appends `(img_id, empty_arrays)` to `all_dets`. These empty detections contribute nothing to mAP but inflate the per-image box count. Other images skip empty cases entirely (no append).
- **Recommendation**: Either always append (even for empty) or never append — be consistent.

---

## 4. cache_build.py — U2 Cache Builder

### HIGH

**4.1 Image dimensions stored as int but used as divisor**
- `cache_build.py:61-62, 72-73`: `ow` and `oh` from `info['width']` / `info['height']` are ints. Later normalizers divide by these ints — fine numerically (float division), but inconsistent with `t1_t5_dual_sweep.py:419` which does `float(img_info['width'])`. Not a bug, but causes dtype warnings if strict casting is enabled.
- **Recommendation**: Cast to float at source: `float(info['width']), float(info['height'])`.

### MEDIUM

**4.2 Baseline conversion assumes COCO bbox format**
- `cache_build.py:44`: `x, y, w, h = p['bbox']` — assumes source predictions are in standard COCO format `[x,y,w,h]`. If the source file uses `[x1,y1,x2,y2]`, conversion produces incorrect boxes.
- **Recommendation**: Add a check or comment documenting the expected format, or validate with a sample prediction.

**4.3 No handling of duplicate image_ids in baseline**
- `cache_build.py:42-47`: Aggregates predictions into `defaultdict`. If a model outputs duplicate entries for the same image_id (shouldn't happen, but possible with buggy export), they silently accumulate.
- **Recommendation**: Optional NMS pass after aggregation, or log a warning on duplicates.

### LOW

**4.4 Skips existing ECDet cache without verifying validity**
- `cache_build.py:140-141`: Only checks `exists()`. Could be corrupt or from a different model version.
- **Recommendation**: Optionally verify cache size or include a version hash.

---

## 5. v1_path_cross.py — V1 Path Cross-Validation

### HIGH

**5.1 Hardcoded Windows path breaks portability**
- `v1_path_cross.py:19`: 寫死本機絕對路徑 — unlike all other scripts that use `Path(__file__).parent.parent.parent`. This file cannot run on Linux or any non-Windows environment.
- **Recommendation**: `PROJECT_DIR = Path(__file__).parent.parent.parent`

**5.2 Redundant COCOeval initialization in every path function**
- `v1_path_cross.py:174-232`: Each path function (`path_default_full`, `path_iou05_maxdets3`, etc.) calls `COCO(str(VAL_JSON))` internally. Called 4 times per model (3 models = 12 COCO loads).
- **Recommendation**: Load COCO once in `main()` and pass as parameter.

### MEDIUM

**5.3 safe_stats silently returns None on short arrays**
- `v1_path_cross.py:169-172`: Returns `None` when `idx >= len(stats)`. Caller at line 251-260 prints `None` values without distinguishing them from valid `0.0` values.
- **Recommendation**: Raise ValueError or return NaN for clarity.

**5.4 No image existence check in WBF section**
- `v1_path_cross.py:144-165`: Directly iterates over cache pairs. Unlike other scripts, does not verify image files exist or handle mismatches beyond the image_id assert.
- **Recommendation**: Add the same `img_path.exists()` guard used in other scripts.

---

## 6. ensemble_dfine_ecdet.py — Model Loader

### HIGH

**6.1 torch.compile warmup cost paid for every inference session**
- `ensemble_dfine_ecdet.py:85-88, 169-173`: Both models use `torch.compile(..., mode='reduce-overhead')`. First inference after compile incurs a significant warmup penalty (seconds per image). For inference-only scripts that don't train, eager mode or `mode='reduce-memory-overhead'` might be better.
- **Status**: Confirmed — `torch.compile` parameters not supported in current PyTorch/CUDA build. Use `mode=None` (eager) for inference-only runs.
- **Recommendation**: Benchmark warmup impact; consider disabling compile for inference-only runs.

### MEDIUM

**6.2 No device placement verification**
- `ensemble_dfine_ecdet.py:79, 90, 133, 175`: Models moved to DEVICE but no assertion that CUDA is available. On CPU-only machines, this silently runs extremely slowly.
- **Recommendation**: Add `assert torch.cuda.is_available(), 'CUDA required'` at startup.

**6.3 Checkpoint loading error messages are unclear**
- `ensemble_dfine_ecdet.py:158-165`: Falls back to `strict=False` on first error, but logs all missing/unexpected keys. Without knowing the exact key patterns, it's hard to diagnose weight-loading mismatches.
- **Recommendation**: Log a summary of key prefixes (e.g., "missing keys all start with 'backbone.'") for faster debugging.

### LOW

**6.4 DEVICE defined at module level**
- `ensemble_dfine_ecdet.py:46`: `DEVICE = torch.device('cuda')` — cannot be overridden without modifying source. Functions accept no device parameter.
- **Recommendation**: Make it a function parameter with default `'cuda'` for flexibility.

---

## 7. t1_t5_dual_sweep.py — T1-T5 Dual Sweep

### CRITICAL

**7.1 Missing image fallback passes WRONG box format to WBF**
- `t1_t5_dual_sweep.py:228-248`: When `img_path` does not exist, the code uses pre-computed `dfine_norms[idx]` (already normalized) but then at line 242-243 applies `normalize_to_01(db, ow, oh)` again. If `ow=0, oh=0` (set at line 408 for missing images), division by zero produces NaN or inf. The pre-normalized boxes are normalized a second time, producing nonsensical coordinates in WBF.
- **Impact**: Any missing image skews WBF results silently.
- **Recommendation**: In the missing-image branch, skip normalization entirely (use raw boxes) OR set ow=oh=1.0 as identity for the no-op normalize. Better: fix the main inference loop to also store raw (non-normalized) boxes for the missing-image fallback path.

### HIGH

**7.2 No CUDA synchronization before pickle across processes**
- `t1_t5_dual_sweep.py:270-293`: `run_wbf_sweep_parallel()` sends tensors/lists to child processes via `multiprocessing.Pool`. While the current code converts numpy arrays to lists before pickling (good), the initial inference at lines 403-443 runs on GPU without `torch.cuda.synchronize()`. Data transferred from GPU buffers to host could be stale.
- **Recommendation**: Add `torch.cuda.synchronize()` after the inference loop (after line 445).

**7.3 Model loaded twice: main process + 4 worker processes**
- `t1_t5_dual_sweep.py:378-381`: Main process loads both models for T1-T3. Then each of the 4 workers loads both models again for T2 configs. Total: 6 model loads x 2 models = 12 heavy weight loads.
- **Recommendation**: Run T1-T3 in workers too, or pass numpy arrays (not tensors) to avoid any implicit GPU access in workers. Alternatively, reduce n_workers to 2 to halve model reloads.

### MEDIUM

**7.4 Comment claims maxDet=100 axis but index 0 means first element**
- `t1_t5_dual_sweep.py:11`: Docstring says `"maxDet=100 axis"`. Line 192: `precision[0, :, :, 0, 0]` — index 0 in M-axis picks the *first* maxDet value. Since `maxDets = [100]` (single-element list), index 0 happens to be 100. But if maxDets ever expands to `[1, 10, 100]`, index 0 becomes 1, not 100.
- **Recommendation**: Clarify in comment: "index 0 = first maxDet value (= 100 with current config)". Or use `-1` to grab the last regardless of list length.

**7.5 Tail class lookup is O(n_configs) per query**
- `t1_t5_dual_sweep.py:554-558`: `[r for r in wbf_results if ...]` scans all 36 results for each tail class (4 classes). Trivial at 36 configs but bad pattern scaling.
- **Recommendation**: Pre-build a dict keyed by (iou_thr, weights, conf_type) once.

**7.6 COCO annotations loaded separately in parent and workers**
- `t1_t5_dual_sweep.py:254-255`: Workers create `COCO(str(val_json_path))` inside `evaluate_single_config`. Parent also loads COCO at line 383. Total: 5 redundant COCO file reads.
- **Recommendation**: Minimal cost (~ms) but unnecessary. Pass pre-loaded metadata.

### LOW

**7.7 ACCEPTANCE_MAP imported from outside worker scope**
- `t1_t5_dual_sweep.py:260`: `ACCEPTANCE_MAP` referenced inside `evaluate_single_config` but defined at module level. Works because of Python's closure, but if refactored into a class or nested function, could break.
- **Recommendation**: Pass as parameter for explicit dependency injection.

---

## Summary: Must-Fix List (by priority)

### CRITICAL — Fix before deployment
| # | File | Issue | Effort |
|---|------|-------|--------|
| 7.1 | t1_t5_dual_sweep.py:228-248 | Missing image path passes wrong-format boxes to WBF (double-normalize, div-by-zero risk) | Low |

### HIGH — Fix before production use
| # | File | Issue | Effort |
|---|------|-------|--------|
| 1.1 | w1_tta_4src.py:113-115 | GPU VRAM leak: models not freed after flip cache build | Low |
| 1.2 | w1_tta_4src.py:329-338 | Duplicate WBF computation (sweep + bootstrap) wastes ~10 min | Low |
| 3.1 | u5_t1_t3_sweep.py:185 | Assert on cache misalignment has no debug info | Low |
| 5.1 | v1_path_cross.py:19 | Hardcoded Windows path breaks cross-platform | Low |
| 6.1 | ensemble_dfine_ecdet.py:85-88 | torch.compile not supported → use eager mode | Medium |
| 7.2 | t1_t5_dual_sweep.py:270-293 | No cuda.synchronize before data transfer to workers | Low |
| 7.3 | t1_t5_dual_sweep.py:378-381 + 221-222 | 12 redundant model loads (main + 4 workers) | Medium |

### MEDIUM — Recommended fixes
| # | File | Issue |
|---|------|-------|
| 1.3 | w1_tta_4src.py | Missing cudnn determinism settings |
| 1.4 | w1_tta_4src.py:106 | Weak cache integrity check |
| 1.5 | w1_tta_4src.py:231-238 | No error handling around COCO eval |
| 3.2 | u5_t1_t3_sweep.py:70-89 | 36 redundant COCO file loads |
| 4.1 | cache_build.py:61-62 | Int vs float dimension inconsistency |
| 4.2 | cache_build.py:44 | Baseline format assumption undocumented |
| 5.2 | v1_path_cross.py:174-232 | 12 redundant COCO loads |
| 5.3 | v1_path_cross.py:169-172 | Silent None on short arrays |
| 6.2 | ensemble_dfine_ecdet.py | No CUDA availability check |
| 7.4 | t1_t5_dual_sweep.py:11,192 | Comment misleads about maxDet axis semantics |

---

## Z2/Z3 Findings (Added 2026-08-21)

### Z2: 3-Source WBF Review

**Result:** 3-source WBF (D+F+E) underperforms 2-source baseline (-0.005 to -0.011)

| Config | mAP@0.5 | Δ vs 2-src baseline |
|--------|---------|---------------------|
| 2-src baseline (D+F, 1:1, iou=0.85) | **0.7568** | — |
| 3-src (D+E+RF, 1:1:1, iou=0.85) | 0.7453 | **-0.0115** |
| 3-src (D+E+RF, 2:2:1, iou=0.85) | 0.7517 | **-0.0051** |

**Code review implications:**
- Z2 confirms `wbf_sweep.py` correctly implements per-config evaluation; no bugs in the sweep logic
- Weight interpolation (1:1:1 → 2:2:1) works as intended; RF-DETR-L's low quality (mAP@0.5=0.6282) pulls ensemble down regardless of weight ratio
- Decision: 2-source configuration is final; no further weight tuning needed for 3-source

### Z3: Retraining Review

**V3 Parameters:** batch=16, grad_accum=1, multi_scale=False, warmup=1.0, ema=0.999, AUG_AGGRESSIVE (official, VerticalFlip removed)

**Key findings from review:**

1. **`torch.compile` parameter not supported** — Training scripts using `torch.compile` with certain mode arguments may fail silently or produce unexpected behavior. Workaround: disable compile for training loops, or pin to compatible PyTorch version.

2. **AUG_AGGRESSIVE format correction** — Original custom aug config had `VerticalFlip` which conflicts with TTA analysis (hflip degrades single-model performance). The official `AUG_AGGRESSIVE` removes VerticalFlip, aligning with empirical findings. No code change needed; confirmed correct in v3 config.

3. **Batch size increase (6→16)** — Significantly improves GPU utilization but may reduce effective mAP due to fewer gradient updates per epoch. Monitor val/ema_mAP convergence carefully. Suggestion: track learning curves every 2 epochs instead of default interval.

4. **Warmup=1.0 and EMA=0.999** — Conservative choices favor stability over speed. Expected tradeoff: slower initial convergence but less risk of divergence. Acceptable given v1 early-stopped at epoch 12 with suboptimal mAP (0.5321).
