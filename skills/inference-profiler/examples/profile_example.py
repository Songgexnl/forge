"""Example: profile a small ONNX model and print the operator breakdown.

    pip install onnx onnxruntime numpy
    python examples/profile_example.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper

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

from profile import profile_model


def _make_model(path: Path) -> None:
    rng = np.random.default_rng(0)
    w1 = rng.standard_normal((256, 256)).astype(np.float32)
    w2 = rng.standard_normal((256, 128)).astype(np.float32)
    X = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 256])
    Y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 128])
    W1 = helper.make_tensor("W1", TensorProto.FLOAT, w1.shape, w1.flatten().tolist())
    W2 = helper.make_tensor("W2", TensorProto.FLOAT, w2.shape, w2.flatten().tolist())
    n1 = helper.make_node("MatMul", ["x", "W1"], ["h"])
    n2 = helper.make_node("Relu", ["h"], ["hr"])
    n3 = helper.make_node("MatMul", ["hr", "W2"], ["y"])
    graph = helper.make_graph([n1, n2, n3], "p", [X], [Y], [W1, W2])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    onnx.save(model, str(path))


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        model = tmp / "model.onnx"
        _make_model(model)
        x = np.random.default_rng(1).standard_normal((1, 256)).astype(np.float32)
        stats = profile_model(model, {"x": x}, n_warmup=3, n_runs=10)
        stats.print_report(top_n=5)


if __name__ == "__main__":
    main()
