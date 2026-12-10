"""Self-contained verification for the onnx-export-verify skill.

Builds a small ONNX model (y = ReLU(x @ W + b)) with the onnx builder, then
proves that ``verify_correctness`` correctly passes a matching reference and
fails a wrong one. Runs on CPU with no torch dependency.

    python tests/test_export_verify.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

# Probe several locations for the sibling scripts/ folder so this file runs
# whether the skill folder structure is preserved (repo / downloaded skill) or
# files are flattened into one directory (some agent runtimes copy scripts to an
# isolated temp folder). Standalone entry points are documented in SKILL.md.
for _forge_sp in (
    Path(__file__).resolve().parents[1] / "scripts",
    Path(__file__).resolve().parent / "scripts",
    Path(__file__).resolve().parent,
    Path.cwd() / "scripts",
    Path.cwd(),
):
    if _forge_sp.is_dir():
        sys.path.insert(0, str(_forge_sp))

import numpy as np
import onnx
from onnx import TensorProto, helper

from verify_correctness import verify_onnx_vs_reference


def _build_model(path: Path, w: np.ndarray, b: np.ndarray) -> None:
    X = helper.make_tensor_value_info("x", TensorProto.FLOAT, [None, 4])
    Y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [None, 3])
    W = helper.make_tensor("W", TensorProto.FLOAT, w.shape, w.flatten().tolist())
    B = helper.make_tensor("B", TensorProto.FLOAT, b.shape, b.flatten().tolist())
    matmul = helper.make_node("MatMul", ["x", "W"], ["mm"])
    add = helper.make_node("Add", ["mm", "B"], ["sum"])
    relu = helper.make_node("Relu", ["sum"], ["y"])
    graph = helper.make_graph([matmul, add, relu], "tiny", [X], [Y], [W, B])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, str(path))


def main() -> None:
    rng = np.random.default_rng(42)
    w = rng.standard_normal((4, 3)).astype(np.float32)
    b = rng.standard_normal((3,)).astype(np.float32)
    x = rng.standard_normal((2, 4)).astype(np.float32)

    with tempfile.TemporaryDirectory() as tmp:
        model_path = Path(tmp) / "model.onnx"
        _build_model(model_path, w, b)

        # Reference: numpy implementation of the same graph.
        ref = np.maximum(x @ w + b, 0.0)
        report = verify_onnx_vs_reference(model_path, {"x": x}, {"y": ref})
        assert report["y"] is True, "expected match to pass"

        # Negative check: a shifted reference must FAIL.
        try:
            verify_onnx_vs_reference(model_path, {"x": x}, {"y": ref + 1.0})
        except AssertionError:
            pass  # expected
        else:
            raise AssertionError("expected mismatch to fail verification")

    print("PASS: onnx-export-verify checker works correctly")


if __name__ == "__main__":
    main()
