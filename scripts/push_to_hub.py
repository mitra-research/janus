#!/usr/bin/env python3
"""
Stage and/or upload JANUS checkpoints (`lavsendahal/janus`) as clean inference-only `model.safetensors` + `config.json`.

Usage:
  # Stage locally (no token needed):
  python scripts/push_to_hub.py --export-dir /scratch/railabs/ld258/hf_releases/janus

  # Push staged release to HuggingFace Hub:
  HF_TOKEN=... python scripts/push_to_hub.py --push
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import torch
from safetensors.torch import save_file

HF_REPO = "lavsendahal/janus"
RUNS = Path("/scratch/railabs/ld258/output/ct_triage/janus/runs")
RES_RUNS = Path("/scratch/railabs/ld258/output/ct_triage/janus/JANUS_RESNET")

MODELS = {
    "gap": {
        "arch": "JanusGAP",
        "backbone": "DINOv3",
        "ckpt": RUNS / "JanusGAP/2026-02-10_16-42-53_seed25/checkpoints/gap_best_macro_auc0.8488.pt",
        "desc": "Janus GAP — DINOv3 backbone with global average pooling (baseline).",
        "macro_auc": 0.8488,
        "requires_segmentation_masks": False,
        "requires_scalar_features": False,
    },
    "masked-attn": {
        "arch": "JanusMaskedAttn",
        "backbone": "DINOv3",
        "ckpt": RUNS / "JanusMaskedAttn/2026-02-10_12-43-43_seed25/checkpoints/masked_attn_best_macro_auc0.8667.pt",
        "desc": "Janus Masked Attention — DINOv3 backbone with per-disease organ-masked attention pooling.",
        "macro_auc": 0.8667,
        "requires_segmentation_masks": True,
        "requires_scalar_features": False,
    },
    "scalar-fusion": {
        "arch": "JanusScalarFusion",
        "backbone": "DINOv3",
        "ckpt": RUNS / "JanusScalarFusion/2026-02-11_11-02-50_seed25/checkpoints/scalar_fusion_best_macro_auc0.8332.pt",
        "desc": "Janus Scalar Fusion — DINOv3 backbone concatenated with CT-IDP quantitative phenotypes.",
        "macro_auc": 0.8332,
        "requires_segmentation_masks": True,
        "requires_scalar_features": True,
    },
    "gated-fusion": {
        "arch": "JanusGatedFusion",
        "backbone": "DINOv3",
        "ckpt": RUNS / "JanusGatedFusion/2026-02-10_11-58-42_seed25/checkpoints/gated_fusion_best_macro_auc0.8811.pt",
        "desc": "Janus Gated Fusion (Flagship MICCAI 2026) — Neuro-symbolic CT-IDP gating over organ-routed visual features.",
        "macro_auc": 0.8811,
        "requires_segmentation_masks": True,
        "requires_scalar_features": True,
    },
    "resnet3d-gap": {
        "arch": "JanusResNet3DGAP",
        "backbone": "ResNet3D",
        "ckpt": RES_RUNS / "JanusResNet3DGAP/2026-02-26_18-13-36_seed25/checkpoints/janusresnet3dgap_best_macro_auc0.8318.pt",
        "desc": "Janus 3D ResNet GAP baseline.",
        "macro_auc": 0.8318,
        "requires_segmentation_masks": False,
        "requires_scalar_features": False,
    },
    "resnet3d-masked-attn": {
        "arch": "JanusResNet3DMaskedAttn",
        "backbone": "ResNet3D",
        "ckpt": RES_RUNS / "JanusResNet3DMaskedAttn/2026-02-26_18-14-11_seed25/checkpoints/janusresnet3dmaskedattn_best_macro_auc0.8648.pt",
        "desc": "Janus 3D ResNet with per-disease organ-masked attention pooling.",
        "macro_auc": 0.8648,
        "requires_segmentation_masks": True,
        "requires_scalar_features": False,
    },
}


def build_readme(staged: dict[str, dict]) -> str:
    rows = []
    for k, v in staged.items():
        rows.append(
            f"| `{k}` | {v['backbone']} | `{v['architecture_class']}` | **{v['best_macro_auc']:.4f}** | "
            f"{'Yes' if v['requires_segmentation_masks'] else 'No'} | {'Yes' if v['requires_scalar_features'] else 'No'} |"
        )
    table = "\n".join(rows)
    return f"""---
license: apache-2.0
tags:
  - medical-imaging
  - ct-scan
  - multi-label-classification
  - neuro-symbolic
  - radiology
  - disease-detection
---

# JANUS: Neuro-Symbolic Integration of Quantitative Anatomical Phenotypes & 3D Visual Representations

Official pretrained checkpoints for **JANUS** (*MICCAI 2026*, [arXiv:2605.13813](https://arxiv.org/abs/2605.13813)), evaluated on MERLIN (`n = 5,082` test) and Duke (`n = 2,000` external).

## Variants

| Variant | Backbone | Architecture | Macro AUROC | Organ Masks | CT-IDP Scalars |
| :--- | :--- | :--- | ---: | :---: | :---: |
{table}
"""


def stage_all(export_dir: Path, selected: list[str]) -> dict[str, dict]:
    export_dir.mkdir(parents=True, exist_ok=True)
    staged: dict[str, dict] = {}

    for vname in selected:
        info = MODELS[vname]
        ckpt_p = info["ckpt"]
        if not ckpt_p.exists():
            print(f"[SKIP] Missing checkpoint: {ckpt_p}")
            continue
        vdir = export_dir / vname
        vdir.mkdir(parents=True, exist_ok=True)

        ckpt = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        sd = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
        clean_sd = {k: v.detach().cpu().contiguous().clone() for k, v in sd.items()}

        cfg = ckpt.get("cfg", {}) if isinstance(ckpt, dict) else {}
        model_cfg = cfg.get("model", {}) if isinstance(cfg, dict) else {}
        labels = list(ckpt.get("val_metrics", {}).get("per_disease_auc", {}).keys())

        inf_cfg = {
            "model_family": "janus",
            "model_variant": vname,
            "variant": vname,
            "architecture_class": info["arch"],
            "backbone": info["backbone"],
            "backbone_variant": str(model_cfg.get("variant", "S")).upper(),
            "n_labels": len(labels) or 30,
            "labels": labels if labels else None,
            "image_size": int(model_cfg.get("image_size", 224)),
            "tri_stride": int(model_cfg.get("tri_stride", 1)),
            "best_macro_auc": round(float(ckpt.get("best_metric", info["macro_auc"])), 4),
            "requires_segmentation_masks": info["requires_segmentation_masks"],
            "requires_scalar_features": info["requires_scalar_features"],
        }

        sf_path = vdir / "model.safetensors"
        save_file(clean_sd, str(sf_path))
        (vdir / "config.json").write_text(json.dumps(inf_cfg, indent=2))
        staged[vname] = inf_cfg
        print(f"[JANUS HF Bundle] Staged {vname} ({sf_path.stat().st_size / 1e6:.1f} MB, AUC={inf_cfg['best_macro_auc']}) -> {vdir}")

    inf_script = Path(__file__).parent / "inference_hf.py"
    if inf_script.exists():
        shutil.copy2(inf_script, export_dir / "inference.py")
    (export_dir / "README.md").write_text(build_readme(staged))
    return staged


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--export-dir", type=Path, default=Path("/scratch/railabs/ld258/hf_releases/janus"))
    ap.add_argument("--models", nargs="+", default=list(MODELS.keys()))
    ap.add_argument("--repo-id", type=str, default=HF_REPO)
    ap.add_argument("--push", action="store_true")
    ap.add_argument("--token", type=str, default=os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN"))
    args = ap.parse_args()

    stage_all(args.export_dir, args.models)

    if args.push:
        if not args.token:
            raise SystemExit("ERROR: Provide --token or set HF_TOKEN to upload to HuggingFace Hub.")
        from huggingface_hub import HfApi, create_repo

        create_repo(args.repo_id, token=args.token, exist_ok=True, private=False)
        HfApi().upload_folder(folder_path=str(args.export_dir), repo_id=args.repo_id, token=args.token)
        print(f"Uploaded JANUS release -> https://huggingface.co/{args.repo_id}")


if __name__ == "__main__":
    main()
