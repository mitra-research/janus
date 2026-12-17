#!/usr/bin/env python3
"""
Unified JANUS Inference CLI across all 6 published variants
(`gated-fusion`, `masked-attn`, `resnet3d-masked-attn`, `gap`, `scalar-fusion`, `resnet3d-gap`).

Examples:
  # 1. Mask-free CT-only baseline:
  python scripts/infer.py --ct scan.nii.gz --variant gap

  # 2. Full neuro-symbolic JANUS Gated Fusion with automatic TotalSegmentator + CT-IDP phenotypes:
  python scripts/infer.py --ct scan.nii.gz --variant gated-fusion --auto-segment

  # 3. With precomputed TotalSegmentator masks:
  python scripts/infer.py --ct scan.nii.gz --seg totalseg_total.nii.gz --body totalseg_body.nii.gz --cysts totalseg_kidney_cysts.nii.gz --variant gated-fusion
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from janus.hub import DEFAULT_HF_REPO, list_available_models
from janus.single_scan import predict_single_ct


def main() -> None:
    ap = argparse.ArgumentParser(description="Run JANUS 30-disease neuro-symbolic CT prediction across all 6 variants")
    ap.add_argument("--ct", type=Path, default=None, help="Input CT NIfTI (.nii or .nii.gz)")
    ap.add_argument("--seg", type=Path, default=None, help="Organ segmentation NIfTI (.nii.gz)")
    ap.add_argument("--body", type=Path, default=None, help="Optional body envelope NIfTI (.nii.gz)")
    ap.add_argument("--cysts", type=Path, default=None, help="Optional kidney cysts NIfTI (.nii.gz)")
    ap.add_argument("--pack", type=Path, default=None, help="Prepacked .pt volume (alternative to --ct/--seg)")
    ap.add_argument("--features", type=Path, default=None, help="Optional CT-IDP phenotypes (.parquet or .csv) for gated/scalar fusion")
    ap.add_argument("--auto-segment", action="store_true", help="Run TotalSegmentator automatically if --seg is omitted for a masked variant")
    ap.add_argument("--totalseg-fast", action="store_true", help="Use fast 3 mm TotalSegmentator preview when --auto-segment is active")
    ap.add_argument("--case-id", type=str, default="case_001")
    ap.add_argument(
        "--variant",
        type=str,
        default=None,
        choices=list_available_models(),
        help="JANUS variant (defaults to gated-fusion if masks/auto-segment given, else gap)",
    )
    ap.add_argument(
        "--model-source",
        type=str,
        default=DEFAULT_HF_REPO,
        help=f"HuggingFace repo ID (default: {DEFAULT_HF_REPO}) or local bundle directory",
    )
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--output", type=Path, default=None, help="Optional output .csv or .json path")
    ap.add_argument("--top", type=int, default=15, help="Number of top findings to display (0 = all 30)")
    args = ap.parse_args()

    if args.variant is None:
        args.variant = "gated-fusion" if (args.seg is not None or args.pack is not None or args.auto_segment) else "gap"

    res = predict_single_ct(
        ct_path=args.ct,
        variant=args.variant,
        seg_path=args.seg,
        body_path=args.body,
        cysts_path=args.cysts,
        pack_path=args.pack,
        features_path=args.features,
        auto_segment=bool(args.auto_segment),
        totalseg_fast=bool(args.totalseg_fast),
        case_id=args.case_id,
        model_source=args.model_source,
        device=args.device,
    )

    preds = res["probabilities"]
    ranked = sorted(preds.items(), key=lambda kv: -kv[1])
    shown = ranked[: args.top] if args.top > 0 else ranked
    print(f"\nJANUS ({args.variant} · {res['architecture_class']}) — {args.case_id}")
    print("-" * 58)
    for d, p in shown:
        print(f"  {d:<38} {p:.4f}")

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        if str(args.output).endswith(".json"):
            args.output.write_text(json.dumps(res, indent=2))
        else:
            import pandas as pd

            pd.DataFrame([{"case_id": args.case_id, "variant": args.variant, **preds}]).to_csv(args.output, index=False)
        print(f"\nSaved predictions -> {args.output}")


if __name__ == "__main__":
    main()
