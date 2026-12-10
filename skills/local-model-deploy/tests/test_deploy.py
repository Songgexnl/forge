"""Verification for the local-model-deploy skill.

Generates a service from a tiny ONNX model and validates that the produced
``app.py`` is syntactically valid Python and contains the expected routes /
ONNX Runtime wiring. Does NOT start a server, so it runs without fastapi
installed. Runs on CPU.

    python tests/test_deploy.py
"""

from __future__ import annotations

import ast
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

from generate_service import generate_service


def _make_model(path: Path) -> None:
    w = np.random.default_rng(5).standard_normal((4, 2)).astype(np.float32)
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
        out = generate_service(
            model, tmp / "service", "input", "output", enable_batching=True
        )

        app_py = (out / "app.py").read_text(encoding="utf-8")
        ast.parse(app_py)  # raises SyntaxError on invalid generated code

        required = [
            "FastAPI",
            "@app.get",
            "@app.post",
            "InferenceSession",
            "/health",
            "/predict",
        ]
        for token in required:
            assert token in app_py, f"missing '{token}' in generated app.py"

        for fname in ("Dockerfile", "requirements.txt", "model.onnx"):
            assert (out / fname).is_file(), f"missing generated file {fname}"

    print("PASS: local-model-deploy generated valid service scaffold")


if __name__ == "__main__":
    main()
