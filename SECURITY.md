# Security & Zero-PHI Policy (`JANUS`)

1. **Zero PHI in Git or HuggingFace Releases:** Never commit patient DICOM/NIfTI volumes, clinical radiology reports, or patient-level prediction CSVs.
2. **Inference-Only Safetensors:** HuggingFace bundles strip optimizer states and cluster paths.
3. **Manuscript Isolation:** `/paper/` is strictly `.gitignore`-excluded from code Git.
