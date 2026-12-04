"""Execute experiment and figure cells on tiny synthetic data; no downloads or scientific claims."""

import contextlib
import io
import json
import os
from pathlib import Path
import tempfile

os.environ.setdefault("MPLBACKEND", "Agg")
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
torch.set_num_threads(2)


def smoke():
    with tempfile.TemporaryDirectory(prefix="hw3-smoke-") as tmp:
        os.environ["HW3_OUT_DIR"] = tmp
        os.environ["HW3_DEVICE"] = "cpu"
        os.environ["HW3_WORKERS"] = "0"
        for task, path in enumerate(sorted((ROOT / "notebooks").glob("*.ipynb")), 1):
            ns = {"__name__": "hw3_smoke"}
            notebook = json.loads(path.read_text())
            for index, cell in enumerate(notebook["cells"]):
                if cell["cell_type"] != "code":
                    continue
                source = "".join(cell["source"])
                if "def find_batches" in source:
                    source = source[: source.index("\nCIFAR_DIR = find_batches")]
                elif "SHARED CODE" in source:
                    source = source[
                        : source.index("\nxtr, ytr, xte, yte = load_cifar()")
                    ]
                try:
                    with contextlib.redirect_stdout(io.StringIO()):
                        exec(compile(source, f"{path.name}:cell{index}", "exec"), ns)
                except Exception as exc:
                    raise RuntimeError(f"{path.name}, cell {index} failed") from exc
                if "SHARED CODE" in source:
                    rng = np.random.default_rng(42)
                    ns.update(
                        xtr=rng.integers(0, 256, (100, 3, 32, 32), dtype=np.uint8),
                        ytr=np.tile(np.arange(10, dtype=np.int64), 10),
                        xte=rng.integers(0, 256, (20, 3, 32, 32), dtype=np.uint8),
                        yte=np.tile(np.arange(10, dtype=np.int64), 2),
                        TR_I=np.arange(80),
                        VA_I=np.arange(80, 100),
                    )
                if task == 1 and "def cv_score" in source:
                    ns.update(
                        SEARCH_N=40,
                        SEARCH_EPOCHS=2,
                        KFOLD=2,
                        FINAL_EPOCHS=2,
                        GRIDS={
                            "MLP": dict(hidden=[(16, 8)], lr=[0.001], dropout=[0.0]),
                            "CNN": dict(width=[8], k=[3], lr=[0.001], dropout=[0.0]),
                        },
                    )
                if task == 2 and "def onset" in source:
                    ns.update(EPOCHS=2, WIDTH=4, FC=8)
                if task == 3 and "CNN_CFG =" in source:
                    ns["EPOCHS"] = 2
                if task == 4 and "class HybridNet" in source:
                    ns["EPOCHS"] = 2
            result = Path(tmp) / (
                "task1_final.json" if task == 1 else f"task{task}.json"
            )
            if not result.is_file():
                raise AssertionError(f"Missing output: {result.name}")
            print(
                f"PASS: Task {task} experiment, checkpoint evaluation, summaries, and figure cells on synthetic data."
            )
        figures = list(Path(tmp).glob("*.png"))
        if len(figures) < 15:
            raise AssertionError("Expected figures were not generated.")
        print(
            f"PASS: {len(figures)} figures and all four result files generated in temporary storage."
        )


if __name__ == "__main__":
    smoke()
