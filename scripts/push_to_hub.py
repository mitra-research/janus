#!/usr/bin/env python3
"""
Stage and/or upload JANUS checkpoints (`lavsendahal/janus`) as clean inference-only `model.safetensors` + `config.json`.

Usage:
  # Stage locally:
  python scripts/push_to_hub.py --runs-dir ./runs --export-dir ./releases/janus

  # Push staged release to HuggingFace Hub:
  HF_TOKEN=... python scripts/push_to_hub.py --export-dir ./releases/janus --push
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import torch
from safetensors.torch import save_file

REPO_ROOT = Path(__file__).resolve().parents[1]
HF_REPO = "mitra-research/janus"

MODEL_SPECS = {
    "gated-fusion": {
        "arch": "JanusGatedFusion",
        "backbone": "DINOv3",
        "rel_ckpt": "JanusGatedFusion/2026-02-10_11-58-42_seed25/checkpoints/gated_fusion_best_macro_auc0.8811.pt",
        "val_macro_auc": 0.8811,
        "test_macro_auc": 0.8787,
        "requires_segmentation_masks": True,
        "requires_scalar_features": True,
    },
    "masked-attn": {
        "arch": "JanusMaskedAttn",
        "backbone": "DINOv3",
        "rel_ckpt": "JanusMaskedAttn/2026-02-10_12-43-43_seed25/checkpoints/masked_attn_best_macro_auc0.8667.pt",
        "val_macro_auc": 0.8667,
        "test_macro_auc": 0.8604,
        "requires_segmentation_masks": True,
        "requires_scalar_features": False,
    },
    "resnet3d-masked-attn": {
        "arch": "JanusResNet3DMaskedAttn",
        "backbone": "ResNet3D",
        "rel_ckpt": "JanusResNet3DMaskedAttn/2026-02-26_18-14-11_seed25/checkpoints/janusresnet3dmaskedattn_best_macro_auc0.8648.pt",
        "val_macro_auc": 0.8648,
        "test_macro_auc": 0.8480,
        "requires_segmentation_masks": True,
        "requires_scalar_features": False,
    },
    "gap": {
        "arch": "JanusGAP",
        "backbone": "DINOv3",
        "rel_ckpt": "JanusGAP/2026-02-10_16-42-53_seed25/checkpoints/gap_best_macro_auc0.8488.pt",
        "val_macro_auc": 0.8488,
        "test_macro_auc": 0.8423,
        "requires_segmentation_masks": False,
        "requires_scalar_features": False,
    },
    "scalar-fusion": {
        "arch": "JanusScalarFusion",
        "backbone": "DINOv3",
        "rel_ckpt": "JanusScalarFusion/2026-02-11_11-02-50_seed25/checkpoints/scalar_fusion_best_macro_auc0.8332.pt",
        "val_macro_auc": 0.8332,
        "test_macro_auc": 0.8337,
        "requires_segmentation_masks": True,
        "requires_scalar_features": True,
    },
    "resnet3d-gap": {
        "arch": "JanusResNet3DGAP",
        "backbone": "ResNet3D",
        "rel_ckpt": "JanusResNet3DGAP/2026-02-26_18-13-36_seed25/checkpoints/janusresnet3dgap_best_macro_auc0.8318.pt",
        "val_macro_auc": 0.8318,
        "test_macro_auc": 0.8228,
        "requires_segmentation_masks": False,
        "requires_scalar_features": False,
    },
}


def build_readme(staged: dict[str, dict]) -> str:
    rows = []
    for k, v in staged.items():
        test_str = f"**{v['test_macro_auc']:.4f}**" if v.get("test_macro_auc") else "—"
        rows.append(
            f"| `{k}` | {v['backbone']} | `{v['architecture_class']}` | {v['best_macro_auc']:.4f} | "
            f"{test_str} | {'Yes' if v['requires_segmentation_masks'] else 'No'} | {'Yes' if v['requires_scalar_features'] else 'No'} |"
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

Official pretrained `safetensors` checkpoints for **JANUS** (*MICCAI 2026*, [arXiv:2605.13813](https://arxiv.org/abs/2605.13813)), verified on the Stanford MERLIN official test split (`n = 5,082`).

## Variants

| Variant | Backbone | Architecture | Val Macro-AUROC | Test Macro-AUROC (`n = 5,082`) | Organ Masks | CT-IDP Scalars |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
{table}
"""


def stage_all(runs_dir: Path, resnet_runs_dir: Path, export_dir: Path, selected: list[str]) -> dict[str, dict]:
    export_dir.mkdir(parents=True, exist_ok=True)
    staged: dict[str, dict] = {}

    for vname in selected:
        info = MODEL_SPECS[vname]
        base = resnet_runs_dir if vname.startswith("resnet3d-") else runs_dir
        ckpt_p = base / info["rel_ckpt"]
        if not ckpt_p.exists():
            existing_cfg = export_dir / vname / "config.json"
            if existing_cfg.exists():
                staged[vname] = json.loads(existing_cfg.read_text())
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
            "best_macro_auc": round(float(ckpt.get("best_metric", info["val_macro_auc"])), 4),
            "test_macro_auc": info["test_macro_auc"],
            "requires_segmentation_masks": info["requires_segmentation_masks"],
            "requires_scalar_features": info["requires_scalar_features"],
        }

        sf_path = vdir / "model.safetensors"
        save_file(clean_sd, str(sf_path))
        (vdir / "config.json").write_text(json.dumps(inf_cfg, indent=2))
        staged[vname] = inf_cfg
        print(f"[JANUS HF Bundle] Staged {vname} ({sf_path.stat().st_size / 1e6:.1f} MB) -> {vdir}")

    bundled_stats = REPO_ROOT / "src" / "janus" / "configs" / "feature_stats.json"
    if bundled_stats.exists():
        shutil.copy2(bundled_stats, export_dir / "feature_stats.json")
    if staged:
        (export_dir / "README.md").write_text(build_readme(staged))
    return staged


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", type=Path, default=Path(os.environ.get("JANUS_RUNS_DIR", "./runs")))
    ap.add_argument("--resnet-runs-dir", type=Path, default=Path(os.environ.get("JANUS_RESNET_RUNS_DIR", "./runs_resnet")))
    ap.add_argument("--export-dir", type=Path, default=Path(os.environ.get("JANUS_RELEASE_DIR", "./releases/janus")))
    ap.add_argument("--models", nargs="+", default=list(MODEL_SPECS.keys()))
    ap.add_argument("--repo-id", type=str, default=HF_REPO)
    ap.add_argument("--push", action="store_true")
    ap.add_argument("--token", type=str, default=os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN"))
    args = ap.parse_args()

    stage_all(args.runs_dir, args.resnet_runs_dir, args.export_dir, args.models)

    if args.push:
        if not args.token:
            raise SystemExit("ERROR: Provide --token or set HF_TOKEN to upload to HuggingFace Hub.")
        from huggingface_hub import HfApi, create_repo

        create_repo(args.repo_id, token=args.token, exist_ok=True, private=False)
        HfApi().upload_folder(folder_path=str(args.export_dir), repo_id=args.repo_id, token=args.token)
        print(f"Uploaded JANUS release -> https://huggingface.co/{args.repo_id}")


if __name__ == "__main__":
    main()
