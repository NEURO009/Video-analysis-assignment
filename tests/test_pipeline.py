"""Verification tests for RollNumber_VA_EL_ActionRecognition.ipynb."""

import ast
import csv
import inspect
import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

NOTEBOOK_PATH = Path(__file__).resolve().parents[1] / "RollNumber_VA_EL_ActionRecognition.ipynb"

EXPECTED_SIGNATURES = {
    "load_dataset": [("root", inspect.Parameter.empty), ("classes", inspect.Parameter.empty)],
    "split_by_source": [
        ("labels", inspect.Parameter.empty),
        ("sources", inspect.Parameter.empty),
        ("n_val", 10),
        ("n_test", 10),
        ("seed", 42),
    ],
    "sample_frames": [
        ("path", inspect.Parameter.empty),
        ("num_frames", 16),
        ("start", 0.0),
        ("end", 1.0),
    ],
    "preprocess_frames": [
        ("frames", inspect.Parameter.empty),
        ("resize", 256),
        ("crop", 224),
        ("mean", (0.485, 0.456, 0.406)),
        ("std", (0.229, 0.224, 0.225)),
    ],
    "extract_frame_features": [("path", inspect.Parameter.empty), ("num_frames", 16)],
    "temporal_pool": [("F", inspect.Parameter.empty), ("mode", "mean")],
    "extract_clip_features": [
        ("path", inspect.Parameter.empty),
        ("num_clips", 3),
        ("num_frames", 16),
        ("span", 0.25),
    ],
    "l2_normalize": [("X", inspect.Parameter.empty)],
    "fit_head": [
        ("X_tr", inspect.Parameter.empty),
        ("y_tr", inspect.Parameter.empty),
        ("X_va", inspect.Parameter.empty),
        ("y_va", inspect.Parameter.empty),
        ("Cs", (0.01, 0.1, 1, 10, 100)),
        ("seed", 42),
    ],
    "evaluate_classifier": [
        ("y_true", inspect.Parameter.empty),
        ("y_pred", inspect.Parameter.empty),
        ("n_classes", inspect.Parameter.empty),
    ],
    "top_confusion": [("cm", inspect.Parameter.empty)],
    "motion_gain": [
        ("y_true", inspect.Parameter.empty),
        ("pred_2d", inspect.Parameter.empty),
        ("pred_3d", inspect.Parameter.empty),
    ],
}


def _load_notebook_ast_defs():
    nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    func_sources = {}
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        src = "".join(cell["source"])
        tree = ast.parse(src)
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name in EXPECTED_SIGNATURES:
                func_sources[node.name] = ast.get_source_segment(src, node)
    return nb, func_sources


def _compile_selected_functions(names):
    _, func_sources = _load_notebook_ast_defs()
    ns = {"np": np, "pd": pd, "os": os, "random": __import__("random")}
    for name in names:
        exec(func_sources[name], ns)
    return ns


class TestAssignmentNotebook(unittest.TestCase):
    def test_all_code_cells_valid_python(self):
        nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
        for idx, cell in enumerate(nb["cells"]):
            if cell["cell_type"] == "code":
                src = "".join(cell["source"])
                ast.parse(src, filename=f"cell_{idx}")

    def test_exact_function_signatures(self):
        _, func_sources = _load_notebook_ast_defs()
        self.assertEqual(set(func_sources.keys()), set(EXPECTED_SIGNATURES.keys()))

        for name, expected_params in EXPECTED_SIGNATURES.items():
            tree = ast.parse(func_sources[name])
            fn = tree.body[0]
            args = fn.args
            all_arg_names = [a.arg for a in args.args]
            defaults = [None] * (len(all_arg_names) - len(args.defaults)) + [
                ast.literal_eval(d) for d in args.defaults
            ]
            actual = [
                (arg, inspect.Parameter.empty if d is None and idx < len(all_arg_names) - len(args.defaults) else d)
                for idx, (arg, d) in enumerate(zip(all_arg_names, defaults))
            ]
            self.assertEqual(actual, expected_params, f"Signature mismatch for {name}")

    def test_load_dataset_and_split_by_source(self):
        ns = _compile_selected_functions(["load_dataset", "split_by_source"])
        load_dataset = ns["load_dataset"]
        split_by_source = ns["split_by_source"]

        with tempfile.TemporaryDirectory() as tmp:
            classes = ["ClassA", "ClassB"]
            rows = []
            for cls in classes:
                cdir = Path(tmp) / cls
                cdir.mkdir()
                # 25 groups * 2 clips = 50 clips/class
                for g in range(1, 26):
                    for c in range(1, 3):
                        fname = f"v_{cls}_g{g:02d}_c{c:02d}.avi"
                        (cdir / fname).write_bytes(b"dummy")
                        rows.append((f"{cls}/{fname}", f"{cls}_g{g:02d}"))

            with open(Path(tmp) / "sources.csv", "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["file", "source"])
                w.writerows(rows)

            paths, labels, sources = load_dataset(tmp, classes)
            self.assertEqual(len(paths), 100)
            self.assertEqual(len(labels), 100)
            self.assertEqual(len(sources), 100)
            self.assertEqual(paths[:50], sorted(paths[:50]))

            tr_idx, va_idx, te_idx = split_by_source(labels, sources, n_val=10, n_test=10, seed=42)
            self.assertEqual(len(tr_idx) + len(va_idx) + len(te_idx), 100)
            self.assertEqual(len(te_idx), 20)
            self.assertEqual(len(va_idx), 20)
            self.assertEqual(len(tr_idx), 60)

            s_arr = np.asarray(sources)
            self.assertEqual(len(set(s_arr[tr_idx]) & set(s_arr[va_idx])), 0)
            self.assertEqual(len(set(s_arr[tr_idx]) & set(s_arr[te_idx])), 0)
            self.assertEqual(len(set(s_arr[va_idx]) & set(s_arr[te_idx])), 0)

    def test_temporal_pool_and_l2_normalize(self):
        ns = _compile_selected_functions(["temporal_pool", "l2_normalize"])
        temporal_pool = ns["temporal_pool"]
        l2_normalize = ns["l2_normalize"]

        F = np.array([[1.0, 4.0], [3.0, 2.0]], dtype=np.float32)
        np.testing.assert_allclose(temporal_pool(F, "mean"), [2.0, 3.0])
        np.testing.assert_allclose(temporal_pool(F, "max"), [3.0, 4.0])
        with self.assertRaises(ValueError):
            temporal_pool(F, "sum")

        X = np.array([[3.0, 4.0], [0.0, 0.0], [0.0, 5.0]])
        Xn = l2_normalize(X)
        self.assertFalse(np.isnan(Xn).any())
        np.testing.assert_allclose(Xn[0], [0.6, 0.8])
        np.testing.assert_allclose(Xn[1], [0.0, 0.0])
        np.testing.assert_allclose(Xn[2], [0.0, 1.0])

    def test_top_confusion_and_motion_gain(self):
        ns = _compile_selected_functions(["top_confusion", "motion_gain"])
        top_confusion = ns["top_confusion"]
        motion_gain = ns["motion_gain"]

        cm = np.array([[9, 1, 0], [4, 6, 0], [0, 2, 8]])
        self.assertEqual(top_confusion(cm), (1, 0, 4))

        y_true = np.array([0, 1, 2, 0, 1])
        pred_2d = np.array([0, 0, 2, 1, 1])
        pred_3d = np.array([0, 1, 0, 1, 1])
        mg = motion_gain(y_true, pred_2d, pred_3d)
        self.assertEqual(mg["gained"], [1])
        self.assertEqual(mg["lost"], [2])


if __name__ == "__main__":
    unittest.main()
