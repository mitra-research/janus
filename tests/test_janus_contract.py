"""Automated verification of JANUS package structure, bundled feature stats, and HuggingFace safetensors checkpoints."""

from __future__ import annotations

import os
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def test_janus_package_imports_and_bundled_stats() -> None:
    import janus
    from janus.datamodules.feature_bank import FeatureBank
    from janus.hub import build_and_load_janus, list_available_models, load_janus_safetensors
    from janus.models.janus_model import (
        JanusGAP,
        JanusGatedFusion,
        JanusMaskedAttn,
        JanusScalarFusion,
    )
    from janus.models.janus_resnet3d_model import (
        JanusResNet3DGAP,
        JanusResNet3DMaskedAttn,
    )

    assert JanusGatedFusion is not None
    assert JanusResNet3DMaskedAttn is not None
    assert len(list_available_models()) == 6

    fb = FeatureBank()
    assert len(fb.stats) > 100, "Bundled MERLIN feature_stats.json failed to auto-load"


def test_janus_safetensors_staging_and_strict_loading() -> None:
    from janus.hub import build_and_load_janus, load_janus_safetensors

    bundle = Path(os.environ.get("JANUS_RELEASE_DIR", str(ROOT / "releases" / "janus")))
    if not (bundle / "gated-fusion" / "model.safetensors").exists():
        pytest.skip(f"Local JANUS release bundle not staged at {bundle}")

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

    m_res, cfg_res = build_and_load_janus("resnet3d-masked-attn", repo_or_dir=bundle, device="cpu", strict=True)
    assert cfg_res["best_macro_auc"] > 0.86
    m_gf, cfg_gf = build_and_load_janus("gated-fusion", repo_or_dir=bundle, device="cpu", strict=True)
    assert cfg_gf["best_macro_auc"] > 0.88
