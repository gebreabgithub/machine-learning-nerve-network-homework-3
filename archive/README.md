# Submitted execution snapshots

`executed/` preserves the four user-supplied notebooks byte-for-byte, including saved plots, printed metrics, Colab metadata, and existing errors. Filenames are normalized to remove browser download suffixes; file contents are unchanged.

`manifest.json` records the original source filename, repository path, and SHA-256 checksum. Use `python tools/validate_notebooks.py` from the repository root to verify the archive.

For corrected runnable notebooks, use `notebooks/`. Do not interpret archived outputs as results produced by the corrected code. The original notebooks contain Google Drive paths specific to the submitted runs.
