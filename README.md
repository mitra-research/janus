# JANUS: Neuro-Symbolic Integration of Quantitative Anatomical Phenotypes & Visual Representations

Official implementation and **Live Paper** benchmark suite for **JANUS** (*MICCAI 2026*, [arXiv:2605.13813](https://arxiv.org/abs/2605.13813)), coupling explicit physical 3D **CT-IDP** measurements (`mL`, `mm`, `HU`) with organ-routed visual features through element-wise physiological gating.

- **Pretrained Weights (`6` models in `safetensors`):** [`mitra-research/janus`](https://huggingface.co/mitra-research/janus)
- **Interactive Demo:** [`spaces/mitra-research/janus`](https://huggingface.co/spaces/mitra-research/janus)
- **Segmentation Backend (Published Live Paper):** TotalSegmentator v2 (`total` + `body` + `kidney_cysts` packed into `20` canonical organ & cavity channels + CT-IDP physical phenotypes).

---

## Verified MERLIN Live Paper Benchmark (`n = 5,082` Official Test Split)

Split file `splits/test_ids.txt` SHA-256: `65c040c828c0008f6902496e30da63a9588a62cc2cd6eef6d0a89fce495c84b2`

| HuggingFace Variant | Architecture Class | Backbone | Organ Masks | CT-IDP Scalars | Val Macro-AUROC (`n = 5,018`) | Test Macro-AUROC (`n = 5,082`) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **`gated-fusion`** *(Flagship)* | `JanusGatedFusion` | DINOv3 (`ViT-B/16`, 2.5D) | Yes | Yes (Element-wise gate) | **`0.8811`** | **`0.8787`** (`0.878725`) |
| **`masked-attn`** | `JanusMaskedAttn` | DINOv3 (`ViT-B/16`, 2.5D) | Yes | No | `0.8667` | **`0.8604`** (`0.860363`) |
| **`resnet3d-masked-attn`** | `JanusResNet3DMaskedAttn` | I3ResNet152 (`3D`) | Yes | No | `0.8648` | **`0.8480`** (`0.847951`) |
| `gap` | `JanusGAP` | DINOv3 (`ViT-B/16`, 2.5D) | No | No | `0.8488` | `0.8423` (`0.842333`) |
| `scalar-fusion` | `JanusScalarFusion` | DINOv3 (`ViT-B/16`, 2.5D) | Yes | Yes (Concat) | `0.8332` | `0.8337` (`0.833691`) |
| `resnet3d-gap` | `JanusResNet3DGAP` | I3ResNet152 (`3D`) | No | No | `0.8318` | `0.8228` (`0.822774`) |

---

## Repository Structure

```text
janus/
├── pyproject.toml                  # Installable package (`pip install -e .`)
├── CITATION.cff                    # Citation metadata
├── mitra.yaml                      # MITRA v1.2 scientific contract
├── configs/model_registry.yaml     # Canonical 6-variant HuggingFace Hub registry
├── splits/                         # Official MERLIN train (15,175) / val (5,018) / test (5,082) IDs
├── src/janus/
│   ├── configs/                    # Hydra configs + bundled MERLIN phenotype schema & z-score stats
│   ├── datamodules/                # 20-organ NIfTI packer, FeatureBank & dataset loader
│   ├── models/                     # JanusGatedFusion, JanusMaskedAttn, JanusGAP & 3D ResNet models
│   ├── hub.py                      # HuggingFace Hub & local safetensors model loader
│   ├── train.py                    # Multi-GPU DDP training entrypoint
│   └── inference.py                # Cohort DDP inference & AUROC evaluator
├── scripts/
│   ├── infer.py                    # Single-CT (gap / masked / gated-fusion) & single-pack CLI
│   ├── verify_live_paper.py        # 1-command MERLIN n=5,082 cryptographic benchmark verifier
│   ├── prepack.py                  # Parallel NIfTI -> 224x224x160 20-organ .pt packer
│   └── push_to_hub.py              # Stage & publish clean safetensors to HuggingFace Hub
└── tests/                          # Contract & strict=True checkpoint loading unit tests
```

---

## Installation & Quickstart

```bash
pip install -e .
```

### 1. Single-Scan Inference
```bash
# Mask-free CT-only baseline
python scripts/infer.py --ct scan.nii.gz --variant gap --output preds.csv

# Full neuro-symbolic JANUS Gated Fusion with automatic TotalSegmentator + CT-IDP extraction
python scripts/infer.py --ct scan.nii.gz --variant gated-fusion --auto-segment --output preds.csv

# Or with precomputed TotalSegmentator masks
python scripts/infer.py \
  --ct scan.nii.gz \
  --seg totalseg_multilabel.nii.gz \
  --body body.nii.gz \
  --variant gated-fusion \
  --output preds.csv
```

### 2. Python API
```python
from janus import load_pretrained, list_available_models, predict_single_ct

print(list_available_models())
model, cfg = load_pretrained("gated-fusion", repo_id="mitra-research/janus", device="cuda")
```

### 3. Reproduce the Published MERLIN Live Paper Benchmark (`n = 5,082`)
```bash
python scripts/verify_live_paper.py \
  --variant gated-fusion \
  --pack-root /path/to/merlin/packs \
  --features-parquet /path/to/merlin/features_combined.parquet \
  --labels-csv /path/to/merlin/zero_shot_findings_disease_cls.csv \
  --nproc-per-node 4
```
