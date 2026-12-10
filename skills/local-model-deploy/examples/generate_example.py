"""Example: generate a service for a small ONNX model.

    pip install onnx
    python examples/generate_example.py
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

from generate_service import generate_service


def _make_model(path: Path) -> None:
    w = np.random.default_rng(0).standard_normal((4, 2)).astype(np.float32)
    X = helper.make_tensor_value_info("input", TensorProto.FLOAT, [None, 4])
    Y = helper.make_tensor_value_info("output", TensorProto.FLOAT, [None, 2])
    W = helper.make_tensor("W", TensorProto.FLOAT, w.shape, w.flatten().tolist())
    mm = helper.make_node("MatMul", ["input", "W"], ["output"])
    graph = helper.make_graph([mm], "m", [X], [Y], [W])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    onnx.save(model, str(path))


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        model = tmp / "model.onnx"
        _make_model(model)
        out = generate_service(model, tmp / "service", "input", "output", True)
        print("generated:", out)
        print("files:", sorted(p.name for p in out.iterdir()))


if __name__ == "__main__":
    main()
