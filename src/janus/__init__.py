"""
JANUS: Neuro-Symbolic Integration of Quantitative Anatomical Phenotypes & Visual Representations.

Provides 6 pretrained variants:
  - `gated-fusion` (`JanusGatedFusion`, DINOv3 ViT-B/16 + Organ Masks + CT-IDP Element-Wise Gate)
  - `masked-attn` (`JanusMaskedAttn`, DINOv3 ViT-B/16 + Organ Masks)
  - `resnet3d-masked-attn` (`JanusResNet3DMaskedAttn`, I3ResNet152 + Organ Masks)
  - `gap` (`JanusGAP`, DINOv3 ViT-B/16 Global Average Pooling)
  - `scalar-fusion` (`JanusScalarFusion`, DINOv3 ViT-B/16 + Organ Masks + Scalar Concat)
  - `resnet3d-gap` (`JanusResNet3DGAP`, I3ResNet152 Global Average Pooling)
"""

from .hub import (
    DEFAULT_HF_REPO,
    build_and_load_janus,
    list_available_models,
    load_janus_safetensors,
    load_pretrained,
)
from .single_scan import predict_single_ct

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "DEFAULT_HF_REPO",
    "build_and_load_janus",
    "list_available_models",
    "load_janus_safetensors",
    "load_pretrained",
    "predict_single_ct",
]
