"""Automated verification of JANUS package structure and staged HuggingFace safetensors checkpoints."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def test_janus_package_imports() -> None:
    import janus
    from janus.models.janus_model import (
        JanusGAP,
        JanusMaskedAttn,
        JanusScalarFusion,
        JanusGatedFusion,
    )
    from janus.models.janus_resnet3d_model import (
        JanusResNet3DGAP,
        JanusResNet3DMaskedAttn,
    )
    from janus.hub import build_and_load_janus, load_janus_safetensors

    assert JanusGatedFusion is not None
    assert JanusResNet3DMaskedAttn is not None


def test_janus_safetensors_staging_and_strict_loading() -> None:
    from janus.hub import build_and_load_janus, load_janus_safetensors

    bundle = Path("/scratch/railabs/ld258/hf_releases/janus")
    for var, min_auc in (
        ("gated-fusion", 0.88),
        ("masked-attn", 0.86),
        ("gap", 0.84),
        ("scalar-fusion", 0.83),
        ("resnet3d-masked-attn", 0.86),
    ):
        sd, cfg = load_janus_safetensors(bundle, variant=var)
        assert len(sd) > 10
        assert cfg["best_macro_auc"] >= min_auc

    # Verify strict=True PyTorch instantiation + weight loading across both ResNet3D and DINOv3 GatedFusion!
    m_res, cfg_res = build_and_load_janus("resnet3d-masked-attn", repo_or_dir=bundle, device="cpu", strict=True)
    assert cfg_res["best_macro_auc"] > 0.86
    m_gf, cfg_gf = build_and_load_janus("gated-fusion", repo_or_dir=bundle, device="cpu", strict=True)
    assert cfg_gf["best_macro_auc"] > 0.88
