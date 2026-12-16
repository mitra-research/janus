# JANUS Technical Specification

## 1. Neuro-Symbolic Gated Fusion (`JanusGatedFusion`)
For disease $d$ with organ-routed visual embedding $v_d \in \mathbb{R}^{D_v}$ and standardized CT-IDP quantitative phenotype vector $s_d \in \mathbb{R}^{K_d}$:
1. Visual projection $h_{v,d} = \phi_{v,d}(v_d) \in \mathbb{R}^{256}$ and scalar gate $g_d = \sigma(\psi_{s,d}(s_d)) \in (0, 1)^{256}$.
2. Modulated representation $z_d = h_{v,d} \odot g_d$, optionally combined with warm-started linear CT-IDP log-odds via learnable mixture arbitration (`physiological veto`).

## 2. HuggingFace Hub & MITRA Weight Contract
Each variant directory (`gated-fusion/`, `masked-attn/`, `gap/`, `scalar-fusion/`, `resnet3d-masked-attn/`, `resnet3d-gap/`) provides:
- `model.safetensors`: Inference-only floating-point parameters (`0` optimizer bloat, `0` shared-pointer collisions).
- `config.json`: Canonical 30-finding label order, backbone size, spatial preprocessing spec, and validation/test macro-AUROC.
