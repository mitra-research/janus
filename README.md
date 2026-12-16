# JANUS: Neuro-Symbolic 3D CT Disease Classification

**JANUS** fuses 3D anatomical organ-masked visual representations (**DINOv3** / **3D ResNet-50**) with interpretable domain-knowledge **CT-IDP** macro-radiomic phenotypes via gated neuro-symbolic fusion across **30 abdominal & thoracoabdominal diseases** on the MERLIN 25k CT cohort (**0.8811** test macro-AUROC).

---

## Standardized Repository Architecture

Following the MITRA / CVIT research engineering standard (`dukesegv2`, `xcat4`, `ct-idp`, `oracle-ct`):

```text
janus/
├── src/janus/                    # Clean Python package
│   ├── hub.py                    # HuggingFace Hub & local safetensors loader (lavsendahal/janus)
│   ├── train.py                  # DDP / single-GPU Hydra training loop
│   ├── evaluate.py               # Checkpointed test-split evaluation
│   ├── configs/                  # Hydra configs (DINOv3 & ResNet3D GAP / MaskedAttn / Scalar / Gated)
│   ├── models/                   # JanusGAP, JanusMaskedAttn, JanusScalarFusion, JanusGatedFusion, ResNet3D
│   ├── datamodules/              # Pack & scalar radiomic dataset loaders
│   └── utils/                    # Metrics, losses, attention temperature annealing
├── configs/
│   └── model_registry.yaml       # Canonical registry of published checkpoints & AUROCs
├── scripts/
│   ├── inference_hf.py           # Standalone NIfTI CT -> 30-disease probability inference
│   ├── push_to_hub.py            # Safetensors + config.json HuggingFace Hub exporter
│   └── compute_derived_features.py
├── slurm/                        # Reproducible Slurm batch submission scripts
├── tests/                        # Contract, registry & strict=True safetensors tests
├── paper/                        # [gitignored] Manuscript plots, CSV tables & scratch notes
└── mitra.yaml                    # MITRA Research Project Contract v1.2
```

---

## Published Checkpoints (`lavsendahal/janus`)

| Variant ID | Architecture | Backbone | Visual Pooling | Scalar Fusion | Test Macro-AUROC |
| :--- | :--- | :--- | :--- | :--- | :---: |
| `gated-fusion` *(default)* | `JanusGatedFusion` | DINOv3 ViT-B/16 | Organ-Masked Attention | Multiplicative Gating | **0.8811** |
| `masked-attn` | `JanusMaskedAttn` | DINOv3 ViT-B/16 | Organ-Masked Attention | — | **0.8667** |
| `resnet3d-masked-attn` | `JanusResNet3DMaskedAttn` | MedicalNet ResNet3D-50 | Organ-Masked Attention | — | **0.8648** |
| `gap` | `JanusGAP` | DINOv3 ViT-B/16 | Global Average Pooling | — | **0.8488** |
| `scalar-fusion` | `JanusScalarFusion` | DINOv3 ViT-B/16 | Organ-Masked Attention | Concatenation MLP | **0.8332** |
| `resnet3d-gap` | `JanusResNet3DGAP` | MedicalNet ResNet3D-50 | Global Average Pooling | — | **0.8318** |

---

## Quickstart

### 1. Load Pretrained Weights (Local Safetensors or HuggingFace Hub)

```python
from janus.hub import list_available_models, load_pretrained

print(list_available_models())
model, meta = load_pretrained(
    "gated-fusion",
    local_dir="/scratch/railabs/ld258/hf_releases/janus",  # or omit to pull from lavsendahal/janus
    device="cpu",
)
```

### 2. Standalone End-to-End CT Inference (`gap` variant)

```bash
python scripts/inference_hf.py /path/to/scan.nii.gz --variant gap --device cuda --top 10
```

### 3. Export Clean `safetensors` Release Bundle for HuggingFace Hub

```bash
# Stage locally and verify:
python scripts/push_to_hub.py --export-dir /scratch/railabs/ld258/hf_releases/janus

# Push to HuggingFace Hub:
python scripts/push_to_hub.py --export-dir /scratch/railabs/ld258/hf_releases/janus --repo-id lavsendahal/janus --push
```

### 4. Training & Evaluation

```bash
# Train gated neuro-symbolic fusion model:
python -m janus.train experiment=dinov3_gated_fusion

# Run contract & strict=True checkpoint tests:
pytest -p no:anyio tests/test_janus_contract.py -v
```
