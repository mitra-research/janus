# JANUS Living Project State

## 1. Publication & HuggingFace Release Status
- **Paper:** *MICCAI 2026* / [arXiv:2605.13813](https://arxiv.org/abs/2605.13813)
- **Package:** `janus-ct` (`src/janus/`), standardized to the MITRA two-zone SDK + `paper/scripts/` contract.
- **HuggingFace Release Bundle (`lavsendahal/janus`):** All 6 checkpoints (`gated-fusion`, `masked-attn`, `gap`, `scalar-fusion`, `resnet3d-masked-attn`, `resnet3d-gap`) staged as clean `model.safetensors` + `config.json` at `/scratch/railabs/ld258/hf_releases/janus`.

## 2. Verified Benchmark Summary (30 Abdominal CT Findings)
- **MERLIN Internal Test (`n = 5,082`):**
  - `JanusGAP` (DINOv3 baseline): `0.8488`
  - `JanusScalarFusion`: `0.8332`
  - `JanusMaskedAttn`: `0.8667`
  - **`JanusGatedFusion` (Flagship Neuro-Symbolic Gating):** **`0.8811`**
- **Duke External Cohort (`n = 2,000`):** Zero-shot macro-AUROC `~0.87` with calibrated Brier/ECE and physiological veto suppression of false positives on size- and attenuation-defined diseases.
