"""
MITRA & HuggingFace Hub model loader for JANUS (`lavsendahal/janus`).

Supports loading inference-only `model.safetensors` + `config.json` across all four
JANUS neuro-symbolic variants (`gated-fusion`, `masked-attn`, `scalar-fusion`, `gap`)
and 3D ResNet variants (`resnet3d-masked-attn`, `resnet3d-gap`) from HuggingFace Hub or a local directory.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import torch
from safetensors.torch import load_file

DEFAULT_HF_REPO = "mitra-research/janus"


def _resolve_repo_or_dir(repo_or_dir: Union[str, Path]) -> Union[str, Path]:
    if str(repo_or_dir) == DEFAULT_HF_REPO and os.environ.get("JANUS_RELEASE_DIR"):
        env_dir = Path(os.environ["JANUS_RELEASE_DIR"])
        if env_dir.is_dir():
            return env_dir
    return repo_or_dir


def load_janus_safetensors(
    repo_or_dir: Union[str, Path] = DEFAULT_HF_REPO,
    variant: str = "gated-fusion",
    token: Optional[str] = None,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    """Return `(state_dict, config_dict)` for any published JANUS variant."""
    repo_or_dir = _resolve_repo_or_dir(repo_or_dir)
    p = Path(repo_or_dir)
    if p.is_dir():
        sub = p / variant if (p / variant / "model.safetensors").exists() else p
        weights_path = sub / "model.safetensors"
        cfg_path = sub / "config.json"
    else:
        from huggingface_hub import hf_hub_download

        repo_id = str(repo_or_dir)
        weights_path = Path(hf_hub_download(repo_id=repo_id, filename=f"{variant}/model.safetensors", token=token))
        cfg_path = Path(hf_hub_download(repo_id=repo_id, filename=f"{variant}/config.json", token=token))

    state_dict = load_file(str(weights_path))
    cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {"variant": variant}
    return state_dict, cfg


def build_and_load_janus(
    variant: str = "gated-fusion",
    repo_or_dir: Union[str, Path] = DEFAULT_HF_REPO,
    device: Union[str, torch.device] = "cpu",
    strict: bool = True,
    token: Optional[str] = None,
) -> Tuple[torch.nn.Module, Dict[str, Any]]:
    """Instantiate JANUS model class and load pretrained safetensors weights."""
    state_dict, cfg = load_janus_safetensors(repo_or_dir=repo_or_dir, variant=variant, token=token)
    arch = cfg.get("architecture_class", "")
    n_labels = int(cfg.get("n_labels", 30))

    if arch.startswith("JanusResNet3D"):
        from .models import janus_resnet3d_model as m_res

        cls = getattr(m_res, arch)
        if "trunk.layer3.35.conv1.weight" in state_dict:
            res_backbone = "resnet152"
        elif "trunk.layer3.22.conv1.weight" in state_dict:
            res_backbone = "resnet101"
        else:
            res_backbone = str(cfg.get("backbone_variant", "resnet50"))
        labels = cfg.get("labels")
        if arch == "JanusResNet3DGAP":
            model = cls(num_diseases=n_labels, backbone=res_backbone, pretrained=False)
        else:
            model = cls(num_diseases=n_labels, disease_names=labels, backbone=res_backbone, pretrained=False)
    else:
        from .models import janus_model as m_jan

        cls = getattr(m_jan, arch)
        b_var = cfg.get("backbone_variant", "B")
        img_sz = int(cfg.get("image_size", 224))
        tri_st = int(cfg.get("tri_stride", 1))
        labels = cfg.get("labels")
        if arch == "JanusGAP":
            model = cls(num_diseases=n_labels, variant=b_var, image_size=img_sz, tri_stride=tri_st, pretrained=False)
        else:
            model = cls(num_diseases=n_labels, disease_names=labels, variant=b_var, image_size=img_sz, tri_stride=tri_st, pretrained=False)

    model_keys = set(model.state_dict().keys())
    if any(k.startswith("backbone.model.layer.") for k in model_keys) and any(
        k.startswith("backbone.layer.") for k in state_dict
    ):
        state_dict = {
            ("backbone.model.layer." + k[len("backbone.layer.") :] if k.startswith("backbone.layer.") else k): v
            for k, v in state_dict.items()
        }

    model.load_state_dict(state_dict, strict=strict)
    model.to(device).eval()
    return model, cfg


def list_available_models() -> list[str]:
    """Return canonical published JANUS variant identifiers."""
    return [
        "gated-fusion",
        "masked-attn",
        "resnet3d-masked-attn",
        "gap",
        "scalar-fusion",
        "resnet3d-gap",
    ]


def load_pretrained(
    variant: str = "gated-fusion",
    local_dir: Optional[Union[str, Path]] = None,
    repo_id: str = DEFAULT_HF_REPO,
    device: Union[str, torch.device] = "cpu",
    strict: bool = True,
    token: Optional[str] = None,
) -> Tuple[torch.nn.Module, Dict[str, Any]]:
    """Unified loader matching ct_idp.hub and oracle_ct.hub."""
    target: Union[str, Path] = Path(local_dir) if local_dir is not None else repo_id
    return build_and_load_janus(variant=variant, repo_or_dir=target, device=device, strict=strict, token=token)
