"""Lightweight repository checks suitable for CI; no ML dependencies or dataset needed."""

import hashlib
import json
from pathlib import Path
import nbformat

ROOT = Path(__file__).resolve().parents[1]


def validate():
    notebooks = sorted((ROOT / "notebooks").glob("*.ipynb"))
    assert len(notebooks) == 4, "Expected four reviewed notebooks"
    shared = set()
    setup = set()
    count = 0
    for path in notebooks:
        notebook = nbformat.read(path, as_version=4)
        nbformat.validate(notebook)
        for cell in notebook.cells:
            if cell.cell_type != "code":
                continue
            compile(cell.source, str(path), "exec")
            count += 1
            assert cell.outputs == [] and cell.execution_count is None, (
                f"Stale output in {path.name}"
            )
            if "SHARED CODE" in cell.source:
                shared.add(cell.source)
            if "def find_batches" in cell.source:
                setup.add(cell.source)
    assert len(shared) == len(setup) == 1, "Shared code differs between notebooks"
    for record in json.loads((ROOT / "archive/manifest.json").read_text()):
        assert (
            hashlib.sha256((ROOT / record["archive_path"]).read_bytes()).hexdigest()
            == record["sha256"]
        ), "Archive checksum mismatch"
    print(
        f"PASS: four notebook schemas, {count} Python cells, clean outputs, shared-code consistency, and original-file checksums."
    )


if __name__ == "__main__":
    validate()
