# SeaTrash — Marine Debris Detection (MDImageNet, 34 classes)

[![CI](https://github.com/NextBai/seatrash-marine-debris/actions/workflows/ci.yml/badge.svg)](https://github.com/NextBai/seatrash-marine-debris/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-green.svg)](LICENSE)
[![Model](https://img.shields.io/badge/🤗-model-yellow)](https://huggingface.co/LawrenceBai/seatrash-marine-debris)
[![Results board](https://img.shields.io/badge/HF%20Space-results__board-orange)](https://huggingface.co/spaces/LawrenceBai/seatrash-results)

**Zero-install overview**: the score chain, per-class measurements, the fusion
protocol and the refuted-experiment list are collected on a bilingual static
results board hosted on Hugging Face's free **Static** Space (the free CPU tier of
Gradio/Docker Spaces requires PRO, hence the dependency-free static option):
<https://huggingface.co/spaces/LawrenceBai/seatrash-results>. The three LIVE
weights (1.94 GB) live at
<https://huggingface.co/LawrenceBai/seatrash-marine-debris>. The GitHub account is
`NextBai` and the Hugging Face account is `LawrenceBai` — two identities, one
person.

Public technical record of an entry to the **2026 International Marine Debris
Image Recognition Challenge**. Approach: **three heterogeneous detectors fused with
weighted boxes fusion (WBF)** — the gain comes from source diversity, not from one
bigger model.

> 繁體中文：[README.md](README.md) · Licensing & attribution: [docs/LICENSE_AND_ATTRIBUTION.md](docs/LICENSE_AND_ATTRIBUTION.md)
> Positioning: a **post-deadline technical record** (preliminary round closed
> 2026-09-01). This repository claims no leaderboard placement — only that every
> published number maps to a file or a script.

---

## Results

Validation split of 1,512 images, 34-class macro mAP@0.5 (the metric the organisers
confirmed):

| Configuration | mAP@0.5 |
|---------------|---------|
| D-FINE-X alone | 0.7219 |
| ECDet-X alone | 0.7091 |
| RF-DETR-L alone (epoch-21 EMA) | 0.6829 |
| **3-source WBF 2:2:1 (final)** | **0.7659** |
| Same weights, re-run through the gate | 0.7624 |
| Competition test-set submission | **0.7416315** |

The 3-source win over 2-source is not a visual call: a 1,000-sample bootstrap gives
Δ = +0.0068 with 95% CI [+0.0019, +0.0122] and P(Δ > 0) = 0.9950.
The submitted CSV's SHA256 (`ff8587d7…ffe58`) is hard-coded in the inference script,
which **refuses to overwrite** that artifact.

Full numbers, statistical checks and the reconciliation of two easily-confused pairs of
figures: [docs/results.md](docs/results.md).

## The method in 30 seconds

```
one image → 960×960 letterbox
            ├─ D-FINE-X   (HGNetv2, CNN family)
            ├─ ECDet-X    (EC-ViT, edge-computing family)
            └─ RF-DETR-L  (DINOv2, ViT-DETR family)
                    ↓  all boxes normalised to [0, 1]
            WBF  weights [2, 2, 1] · iou 0.85 · conf avg · top-100 per image
                    ↓
            34-class macro mAP@0.5
```

All three sources are trained on the same data but belong to different backbone
families, so their error distributions do not overlap — that is where the fusion gain
comes from. RF-DETR-L is the weakest source, hence the weight of 1.

**The most expensive fix was not tuning.** WBF was originally handed pixel
coordinates; `ensemble-boxes` clamped them into zero-area boxes and skipped them, which
looked exactly like "fusion does not help". Likewise, forgetting `params.imgIds` in
COCOeval drags a subset evaluation down to 0.03. Cases like these — where the ruler was
broken rather than the model — are collected in
[docs/negative-results.md](docs/negative-results.md) §6.

## Directions the data rejected

| Direction | Measured outcome | Verdict |
|-----------|------------------|---------|
| SAHI sliced inference | best 0.5723 full-set vs 0.7215 baseline; size-stratified +0.22 on small AP, cancelled by medium/large | closed |
| TTA / horizontal flip | 0.7590 (4-source) and 0.7641 (6-source), both below gate | closed |
| Distillation into RF-DETR | 0.6475 in the independent harness (gate 0.6929) | paused |
| Pseudo-labelling fine-tune | 39 boxes / 11 classes at best, after 3 retries (target 2,000 / 25) | cancelled |
| Post-hoc prediction filtering | removed 19% of boxes, ΔmAP −0.0026, two class APs unchanged | ineffective |
| 1,120 px inference resolution | identical to 960 px | no gain |

Why SAHI was doomed here is visible in the data itself: MDImageNet instance-area
distribution is small **0.3%** / medium 12.6% / large 87.1%.

## Quick start

```bash
# 1) Environment (Python 3.12; imports and compilation verified on 3.12.10)
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.lock

# 2) Upstream frameworks (not vendored; pinned commits)
mkdir -p external
git clone https://github.com/Peterande/D-FINE external/D-FINE
git -C external/D-FINE checkout 267a6da6d04c8ad52e54120692896515b9e55981
git clone https://github.com/Intellindust-AI-Lab/EdgeCrafter external/EdgeCrafter
git -C external/EdgeCrafter checkout 5085388d212e904af063e82124bd62cf6ba2f809

# 3) Asset guidance and directory scaffolding
python scripts/fetch_data.py --guide
python scripts/fetch_data.py --mkdirs

# 4) Place the three LIVE checkpoints under models/ (URLs and SHA256: models/README.md)

# 5) Prove the evaluator first, then run inference
python eval_map50.py --self-test
python ensemble/scripts/optimized_inference.py --mode val
```

Checks that need no GPU:

```bash
python -m pytest                              # docs ↔ code consistency tests
python tools/zh_variant_scan.py               # Traditional-Chinese consistency gate
python tools/repo_hygiene.py                  # drive literals, line endings, compileall, agent files
```

## What this repository does and does not ship

| Included | Deliberately excluded (reason) |
|----------|--------------------------------|
| Fusion / inference / evaluation code | Images and annotations (~11 GB, per-source consent) |
| 34-class config, class mapping, **authoritative split ids** | Training weights (1.94 GB → Hugging Face) |
| `data/MANIFEST.json` (counts / SHA256 / licences / verification state) | Prediction caches, logs, tensorboard |
| Probe scripts and PHASE0/3/4 reports | Challenge briefings and design specs (not public material) |
| 39 archived scripts from rejected lines (`archive/`) | Failed weights (size, and to prevent misuse) |

**The evaluator passes four self-consistency gates before any number is quotable**:
GT-as-prediction = 1.0000, coordinate perturbation 0.9422, fully shuffled labels
**0.00537**, empty predictions 0. That third gate is the project's key prior —
the bottleneck is misclassification, not localisation. Raw output is shipped:
[docs/evidence/E4_self_consistency.json](docs/evidence/E4_self_consistency.json).

## Documentation

| Goal | File |
|------|------|
| Numbers and statistical tests | [docs/results.md](docs/results.md) |
| Pipeline and contract constants | [docs/architecture.md](docs/architecture.md) |
| Full environment and commands | [docs/reproduction.md](docs/reproduction.md) |
| Data sources, class distribution, tail handling | [docs/dataset-sources.md](docs/dataset-sources.md) |
| What not to retry (negative results) | [docs/negative-results.md](docs/negative-results.md) |
| Submission spec and final parameters | [docs/INFER.md](docs/INFER.md) |
| Experiment-by-experiment history | [docs/ENSEMBLE.md](docs/ENSEMBLE.md) |
| Sources / versions / SHA256 lookup | [docs/SOURCES.md](docs/SOURCES.md) |
| Layout and layering logic | [docs/PROJECT_STRUCTURE.md](docs/PROJECT_STRUCTURE.md) |
| Weight download | [models/README.md](models/README.md) |

## Environment

| Item | Value |
|------|-------|
| Python | 3.12 |
| PyTorch | 2.11.0+cu128 (CUDA 12.8) |
| GPU | single RTX 5090 32 GB, BF16 AMP |
| Throughput | 7.28 img/s on the 2,092-image test set (batch 8) |
| Dependencies | `requirements.lock` (extra research-branch packages: reproduction §1) |

## Licence and attribution

- Code in this repository: **Apache-2.0** ([LICENSE](LICENSE)).
- Upstream: D-FINE and EdgeCrafter are both Apache-2.0 (verified against the `LICENSE`
  text inside the archived clones).
- Data: MDImageNet is published by the **National Academy of Marine Research (NAMR)**
  under CC BY 4.0. SeaClear is disabled in this release because its licence status could
  not be established from the archived assets.
- This was a **team entry**. The repository represents the detection chain (data pipeline,
  three-source training, fusion inference, evaluation). Mentors and collaborators are
  referred to by role, with no personal identifiers (see LICENSE_AND_ATTRIBUTION §5).

## Citation

```bibtex
@misc{seatrash2026,
  title  = {SeaTrash: Multi-source WBF Ensemble for Marine Debris Detection (MDImageNet)},
  year   = {2026},
  url    = {https://github.com/NextBai/seatrash-marine-debris},
  note   = {Val mAP@0.5 0.7659 (3-source WBF); test submission 0.7416315. Data: MDImageNet (NAMR, CC BY 4.0).}
}
```
