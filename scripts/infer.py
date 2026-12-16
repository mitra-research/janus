#!/usr/bin/env python3
"""
Unified JANUS Inference CLI across all 6 published variants (`gated-fusion`, `masked-attn`, `gap`, `scalar-fusion`, `resnet3d-masked-attn`, `resnet3d-gap`).

Supports:
  1. CT-only inference (`--ct scan.nii.gz --variant gap`)
  2. Organ-masked inference (`--ct scan.nii.gz --seg seg.nii.gz --variant masked-attn`)
  3. Full neuro-symbolic gated-fusion inference (`--ct scan.nii.gz --seg seg.nii.gz [--features features.parquet] --variant gated-fusion`; auto-extracts CT-IDP phenotypes if `ct_idp` is installed and `--features` is omitted)
  4. Prepacked tensor inference (`--pack case_001.pt [--features features.parquet]`)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import nibabel as nib
import numpy as np
import pandas as pd
import torch
from scipy.ndimage import zoom as scipy_zoom

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from janus.configs.disease_config import get_all_diseases
from janus.datamodules.dataset import _align_spatial_3d, janus_collate_fn
from janus.datamodules.packing import JanusPacker
from janus.hub import DEFAULT_HF_REPO, build_and_load_janus, list_available_models


def _load_ct_only(ct_path: Path) -> torch.Tensor:
    nii = nib.as_closest_canonical(nib.load(str(ct_path)))
    vol = nii.get_fdata(dtype=np.float32)
    spacing = np.abs(np.diag(nii.affine)[:3])

    z1 = spacing / np.array([1.5, 1.5, 3.0])
    if not np.allclose(z1, 1.0, atol=0.01):
        vol = scipy_zoom(vol, z1, order=1, mode="nearest")
    z2 = np.array([224, 224, 160]) / np.array(vol.shape)
    if not np.allclose(z2, 1.0, atol=0.01):
        vol = scipy_zoom(vol, z2, order=1, mode="nearest")

    vol = np.transpose(vol, (2, 1, 0))  # [X, Y, Z] -> [D, H, W]
    vol = (np.clip(vol, -1000.0, 1000.0) + 1000.0) / 2000.0
    return torch.from_numpy(vol).unsqueeze(0).unsqueeze(0)


def _resolve_features_row(args: argparse.Namespace) -> pd.Series | None:
    if args.features is not None:
        df = pd.read_parquet(args.features) if str(args.features).endswith(".parquet") else pd.read_csv(args.features)
        if "case_id" in df.columns:
            df = df.set_index("case_id")
        if args.case_id in df.index:
            row = df.loc[args.case_id]
            return row.iloc[0] if isinstance(row, pd.DataFrame) else row
        return df.iloc[0]

    if args.ct is not None and args.seg is not None:
        sibling_ct_idp = REPO_ROOT.parent / "ct-idp" / "src"
        if sibling_ct_idp.is_dir() and str(sibling_ct_idp) not in sys.path:
            sys.path.insert(0, str(sibling_ct_idp))
        try:
            from ct_idp.extraction.batch import process_single_case
            from ct_idp.extraction.constants import get_mapping
            from ct_idp.extraction.extractors import (
                AppendixExtractor,
                BoneExtractor,
                BowelExtractor,
                CardiothoracicExtractor,
                FluidGasExtractor,
                HepatobiliaryExtractor,
                KidneyExtractor,
                OrganMorphologyExtractor,
                VascularExtractor,
            )

            masks = {"organ_seg": str(args.seg)}
            if args.body:
                masks["body"] = str(args.body)
            if args.cysts:
                masks["cyst"] = str(args.cysts)
            res = process_single_case(
                case_id=args.case_id,
                image_path=str(args.ct),
                mask_paths=masks,
                extractors=[
                    OrganMorphologyExtractor(),
                    CardiothoracicExtractor(),
                    HepatobiliaryExtractor(),
                    VascularExtractor(),
                    BowelExtractor(),
                    FluidGasExtractor(),
                    BoneExtractor(),
                    KidneyExtractor(),
                    AppendixExtractor(),
                ],
                mapping=get_mapping("totalsegmentator"),
            )
            if res["status"] == "success":
                return pd.Series(res["features"])
        except ImportError:
            pass
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description="Run JANUS 30-disease neuro-symbolic CT prediction")
    ap.add_argument("--ct", type=Path, default=None, help="Input CT NIfTI (.nii or .nii.gz)")
    ap.add_argument("--seg", type=Path, default=None, help="Organ segmentation NIfTI (.nii.gz)")
    ap.add_argument("--body", type=Path, default=None, help="Optional body envelope NIfTI (.nii.gz)")
    ap.add_argument("--cysts", type=Path, default=None, help="Optional kidney cysts NIfTI (.nii.gz)")
    ap.add_argument("--pack", type=Path, default=None, help="Prepacked .pt volume (alternative to --ct/--seg)")
    ap.add_argument("--features", type=Path, default=None, help="Optional CT-IDP phenotypes (.parquet or .csv) for gated/scalar fusion")
    ap.add_argument("--case-id", type=str, default="case_001")
    ap.add_argument("--variant", type=str, default=None, choices=list_available_models(),
                    help="JANUS variant (defaults to gated-fusion if --seg/--pack given, else gap)")
    ap.add_argument("--model-source", type=str, default=DEFAULT_HF_REPO,
                    help=f"HuggingFace repo ID (default: {DEFAULT_HF_REPO}) or local bundle directory")
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--output", type=Path, default=None, help="Optional output .csv or .json path")
    ap.add_argument("--top", type=int, default=10, help="Number of top findings to display (0 = all)")
    args = ap.parse_args()

    if args.variant is None:
        args.variant = "gated-fusion" if (args.seg is not None or args.pack is not None) else "gap"

    device = torch.device(args.device)
    model, cfg = build_and_load_janus(
        variant=args.variant,
        repo_or_dir=args.model_source,
        device=device,
        strict=True,
    )

    needs_masks = bool(cfg.get("requires_segmentation_masks", False))
    needs_scalars = bool(cfg.get("requires_scalar_features", False))

    if not needs_masks and args.pack is None:
        if args.ct is None:
            raise SystemExit("Provide --ct (NIfTI) or --pack (.pt).")
        batch = {"image": _load_ct_only(args.ct).to(device)}
    else:
        if args.pack is not None:
            pack = torch.load(args.pack, map_location="cpu", weights_only=False)
        else:
            if args.ct is None or args.seg is None:
                raise SystemExit(f"Variant '{args.variant}' requires organ masks: pass (--ct and --seg) or --pack.")
            packer = JanusPacker(
                target_spacing=(1.5, 1.5, 3.0),
                target_shape=(224, 224, 160),
                hu_range=(-1000.0, 1000.0),
            )
            pack = packer.build_pack(
                image_path=args.ct,
                seg_path=args.seg,
                case_id=args.case_id,
                body_mask_path=args.body,
                kidney_cyst_path=args.cysts,
            )

        features_row = _resolve_features_row(args) if needs_scalars else None
        if needs_scalars and features_row is None:
            raise SystemExit(
                f"Variant '{args.variant}' requires CT-IDP scalar features: pass --features (.parquet/.csv) or install ct-idp with (--ct and --seg)."
            )

        image = _align_spatial_3d(pack["image"].permute(0, 3, 2, 1).contiguous().float())
        masks = _align_spatial_3d(pack["masks"].permute(0, 3, 2, 1).contiguous().float())
        meta = dict(pack.get("meta", {}))
        sp = meta.get("spacing_final_mm", [1.5, 1.5, 3.0])
        meta["spacing_final_mm"] = [sp[2], sp[1], sp[0]]
        item = {
            "image": image,
            "masks": masks,
            "features_row": features_row,
            "labels": torch.zeros(int(cfg.get("n_labels", 30)), dtype=torch.float32),
            "meta": meta,
            "case_id": args.case_id,
        }
        batch = janus_collate_fn([item])
        batch["image"] = batch["image"].to(device)
        batch["masks"] = batch["masks"].to(device)
        if "disease_rois" in batch:
            batch["disease_rois"] = {k: v.to(device) for k, v in batch["disease_rois"].items()}

    with torch.no_grad():
        out = model(batch)
        logits = out[0] if isinstance(out, tuple) else out
        probs = torch.sigmoid(logits)[0].detach().cpu().tolist()

    diseases = cfg.get("labels") or get_all_diseases()[: len(probs)]
    preds = dict(zip(diseases, probs))

    ranked = sorted(preds.items(), key=lambda kv: -kv[1])
    shown = ranked[: args.top] if args.top > 0 else ranked
    print(f"\nJANUS ({args.variant}) — {args.case_id}")
    print("-" * 52)
    for d, p in shown:
        print(f"  {d:<38} {p:.4f}")

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        if str(args.output).endswith(".json"):
            args.output.write_text(json.dumps({"case_id": args.case_id, "variant": args.variant, "probabilities": preds}, indent=2))
        else:
            pd.DataFrame([{"case_id": args.case_id, **preds}]).to_csv(args.output, index=False)
        print(f"\nSaved predictions -> {args.output}")


if __name__ == "__main__":
    main()
