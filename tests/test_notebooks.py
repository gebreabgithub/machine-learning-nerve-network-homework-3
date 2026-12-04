"""Fast checks of the actual notebook source; never runs a full training experiment."""

import ast
import hashlib
import json
import os
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch
import io

import nbformat
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = sorted((ROOT / "notebooks").glob("*.ipynb"))


def code_containing(path, marker):
    notebook = json.loads(path.read_text())
    return next(
        "".join(c["source"])
        for c in notebook["cells"]
        if marker in "".join(c["source"])
    )


class NotebookChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.temp = tempfile.TemporaryDirectory()
        with patch.dict(
            os.environ,
            {
                "HW3_OUT_DIR": cls.temp.name + "/out",
                "HW3_CACHE_DIR": cls.temp.name + "/cache",
                "HW3_DEVICE": "cpu",
                "HW3_WORKERS": "0",
            },
        ):
            cls.ns = {"__name__": "hw3_test_definitions"}
            setup = code_containing(NOTEBOOKS[0], "def find_batches")
            exec(setup[: setup.index("\nCIFAR_DIR = find_batches")], cls.ns)
            shared = code_containing(NOTEBOOKS[0], "SHARED CODE")
            exec(shared[: shared.index("\nxtr, ytr, xte, yte = load_cifar()")], cls.ns)
        cls.ns["LOCAL_OUT_DIR"] = Path(cls.temp.name) / "fallback"
        hybrid = code_containing(NOTEBOOKS[3], "class HybridNet")
        tree = ast.parse(hybrid)
        definitions = [
            n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))
        ]
        exec(
            compile(ast.Module(body=definitions, type_ignores=[]), "<hybrid>", "exec"),
            cls.ns,
        )

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_notebook_schema_syntax_and_clean_outputs(self):
        self.assertEqual(len(NOTEBOOKS), 4)
        for path in NOTEBOOKS:
            notebook = nbformat.read(path, as_version=4)
            nbformat.validate(notebook)
            for cell in notebook.cells:
                if cell.cell_type == "code":
                    compile(cell.source, str(path), "exec")
                    self.assertEqual(cell.outputs, [])
                    self.assertIsNone(cell.execution_count)

    def test_original_files_preserved(self):
        for row in json.loads((ROOT / "archive/manifest.json").read_text()):
            self.assertEqual(
                hashlib.sha256((ROOT / row["archive_path"]).read_bytes()).hexdigest(),
                row["sha256"],
            )

    def test_shared_code_is_identical(self):
        self.assertEqual(len({code_containing(p, "SHARED CODE") for p in NOTEBOOKS}), 1)
        self.assertEqual(
            len({code_containing(p, "def find_batches") for p in NOTEBOOKS}), 1
        )

    def test_models_forward_backward_and_active_parameters(self):
        models = [self.ns["MLP"]((16, 8)), self.ns["CNN"](width=4, fc=8)]
        models += [
            self.ns["HybridNet"](dim=16, **flags)
            for flags in [{}, {"use_cnn": False}, {"use_mlp": False}]
        ]
        counts = []
        for model in models:
            logits = model(torch.randn(2, 3, 32, 32))
            self.assertEqual(tuple(logits.shape), (2, 10))
            torch.nn.functional.cross_entropy(logits, torch.tensor([0, 1])).backward()
            self.assertTrue(all(p.grad is not None for p in model.parameters()))
            counts.append(sum(p.numel() for p in model.parameters()))
        self.assertLess(counts[3], counts[2])
        self.assertLess(counts[4], counts[2])
        with self.assertRaises(ValueError):
            self.ns["HybridNet"](use_cnn=False, use_mlp=False)

    def test_cpu_training_checkpoint_and_clean_metrics(self):
        self.ns["seed_all"](0)
        images = np.random.default_rng(1).integers(
            0, 256, (16, 3, 32, 32), dtype=np.uint8
        )
        labels = np.arange(16, dtype=np.int64) % 10
        loader = self.ns["make_loader"](images, labels, bs=8, shuffle=True)
        model = self.ns["MLP"]((16, 8), dropout=0.3)
        history, state = self.ns["fit"](model, loader, loader, epochs=2, verbose=False)
        self.assertEqual(len(history["optimization_loss"]), 2)
        self.assertTrue(all(v.device.type == "cpu" for v in state.values()))
        clean = self.ns["make_loader"](images, labels, bs=8)
        loss, accuracy = self.ns["run_epoch"](model, clean)
        self.assertAlmostEqual(history["train_loss"][-1], loss, places=6)
        self.assertAlmostEqual(history["train_acc"][-1], accuracy)
        model.load_state_dict(state)
        _, best_accuracy = self.ns["run_epoch"](model, clean)
        self.assertAlmostEqual(best_accuracy, max(history["val_acc"]))
        self.ns["synchronize"]()  # Must be a no-op on CPU.

    def test_activation_proxy_restores_mode_and_hooks(self):
        model = self.ns["CNN"](width=4, fc=8).train()
        self.assertGreater(self.ns["activation_mem_mb"](model, batch=2), 0)
        self.assertTrue(model.training)
        self.assertTrue(all(not m._forward_hooks for m in model.modules()))

    def test_augmented_loader_requires_clean_evaluation(self):
        from torchvision.transforms import v2 as T

        x = np.zeros((8, 3, 32, 32), dtype=np.uint8)
        y = np.arange(8, dtype=np.int64)
        loader = self.ns["make_loader"](x, y, bs=4, transform=T.RandomHorizontalFlip())
        with self.assertRaises(ValueError):
            self.ns["fit"](self.ns["MLP"]((8, 4)), loader, epochs=1, verbose=False)
        clean = self.ns["make_loader"](x, y, bs=4)
        h, _ = self.ns["fit"](
            self.ns["MLP"]((8, 4)),
            loader,
            clean,
            epochs=1,
            verbose=False,
            clean_train_loader=clean,
        )
        self.assertTrue(np.isfinite(h["train_loss"]).all())

    def test_stratified_cv_excludes_holdout(self):
        from sklearn.model_selection import train_test_split

        y = np.repeat(np.arange(10), 100)
        train, val = train_test_split(
            np.arange(len(y)), test_size=100, stratify=y, random_state=2
        )
        sub, _ = train_test_split(
            train, train_size=600, stratify=y[train], random_state=1
        )
        self.assertEqual(len(np.intersect1d(sub, val)), 0)
        for tr, va in self.ns["kfold_indices"](y[sub], 3):
            self.assertEqual(len(np.intersect1d(tr, va)), 0)
            self.assertEqual(len(np.unique(np.r_[tr, va])), len(sub))
            np.testing.assert_array_equal(np.bincount(y[sub[va]]), np.full(10, 20))
        task1 = code_containing(NOTEBOOKS[0], "def cv_score")
        calls = [
            node
            for node in ast.walk(ast.parse(task1))
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "train_test_split"
        ]
        self.assertEqual(len(calls), 1)
        self.assertEqual(ast.unparse(calls[0].args[0]), "TR_I")
        self.assertIn('accs.append(h["val_acc"][-1])', task1)

    def test_archive_members_are_not_arbitrarily_extracted(self):
        archive = Path(self.temp.name) / "fixture.tar"
        with tarfile.open(archive, "w") as out:
            for name in self.ns["BATCH_NAMES"] + ["../../escape"]:
                entry = tarfile.TarInfo("cifar-10-batches-py/" + name)
                entry.size = 1
                out.addfile(entry, io.BytesIO(b"x"))
        result = Path(self.ns["find_batches"](str(archive)))
        self.assertEqual(
            set(p.name for p in result.iterdir()), set(self.ns["BATCH_NAMES"])
        )
        self.assertFalse((Path(self.temp.name) / "escape").exists())
        bad = Path(self.temp.name) / "symlink.tar"
        with tarfile.open(bad, "w") as out:
            entry = tarfile.TarInfo("cifar-10-batches-py/data_batch_1")
            entry.type = tarfile.SYMTYPE
            entry.linkname = "/etc/passwd"
            out.addfile(entry)
        with self.assertRaises(ValueError):
            self.ns["find_batches"](str(bad))
        with self.assertRaises(FileNotFoundError):
            self.ns["find_batches"]("/missing/data.tar.gz")

    def test_atomic_save_falls_back_after_permission_error(self):
        old = self.ns["OUT_DIR"]
        self.ns["OUT_DIR"] = str(Path(self.temp.name) / "broken")

        def writer(path):
            if path.parent.name == "broken":
                raise PermissionError("simulated Drive error")
            path.write_text("saved")

        try:
            with self.assertWarns(UserWarning):
                result = Path(self.ns["artifact_path"]("result.json", writer))
            self.assertEqual(result.read_text(), "saved")
            self.assertEqual(result.parent, self.ns["LOCAL_OUT_DIR"])
            self.assertEqual(list((Path(self.temp.name) / "broken").iterdir()), [])
        finally:
            self.ns["OUT_DIR"] = old

    def test_task1_dependency_and_task4_inference_timer(self):
        self.assertIn(
            'SELECTED = TASK1["CNN"]["cfg"]', code_containing(NOTEBOOKS[2], "CNN_CFG =")
        )
        self.assertIn(
            'CNN_LR = SELECTED["lr"]', code_containing(NOTEBOOKS[2], "CNN_CFG =")
        )
        code = code_containing(NOTEBOOKS[3], "variants =")
        self.assertLess(
            code.index("inference_seconds ="), code.index("activation_mem_mb(m)")
        )
        self.assertIn("infer_s_10k=inference_seconds", code)
        with self.assertRaises(FileNotFoundError):
            self.ns["load_task1_results"]()

    def test_overfitting_onset_patience(self):
        source = code_containing(NOTEBOOKS[1], "def onset")
        node = next(
            n
            for n in ast.parse(source).body
            if isinstance(n, ast.FunctionDef) and n.name == "onset"
        )
        ns = {"np": np}
        exec(compile(ast.Module(body=[node], type_ignores=[]), "<onset>", "exec"), ns)
        self.assertIsNone(ns["onset"]([1, 0.9, 0.8], [1, 0.8, 0.6]))
        self.assertEqual(ns["onset"]([1, 0.9, 0.95, 0.96], [1, 0.8, 0.7, 0.6]), 3)
        self.assertIsNone(ns["onset"]([1, 0.9, 0.95, 0.89], [1, 0.8, 0.7, 0.6]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
