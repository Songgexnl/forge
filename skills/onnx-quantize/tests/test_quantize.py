"""Verification for the onnx-quantize skill.

Builds a small MatMul model, runs dynamic quantization, and asserts:
  * the quantized model loads and runs in ONNX Runtime,
  * outputs stay close to the baseline (within quantization tolerance),
  * the file size shrinks (weights 128x128 fp32 -> int8).

Runs on CPU.

    python tests/test_quantize.py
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
import onnxruntime as ort
from onnx import TensorProto, helper
from onnxruntime.quantization import QuantType, quantize_dynamic

from compare_accuracy import cosine


def _build_model(path: Path) -> None:
    rng = np.random.default_rng(7)
    w = rng.standard_normal((128, 128)).astype(np.float32)
    X = helper.make_tensor_value_info("x", TensorProto.FLOAT, [None, 128])
    Y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [None, 128])
    W = helper.make_tensor("W", TensorProto.FLOAT, w.shape, w.flatten().tolist())
    matmul = helper.make_node("MatMul", ["x", "W"], ["y"])
    graph = helper.make_graph([matmul], "qtest", [X], [Y], [W])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, str(path))


def _run(path: Path, x: np.ndarray) -> np.ndarray:
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    return ort.InferenceSession(
        str(path), sess_options=so, providers=["CPUExecutionProvider"]
    ).run(None, {"x": x})[0]


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp) / "base.onnx"
        quant = Path(tmp) / "quant.onnx"
        _build_model(base)
        quantize_dynamic(str(base), str(quant), weight_type=QuantType.QUInt8)

        assert quant.is_file(), "quantized model was not created"
        x = np.random.default_rng(3).standard_normal((2, 128)).astype(np.float32)
        b = _run(base, x)
        q = _run(quant, x)
        assert b.shape == q.shape, f"shape mismatch {b.shape} vs {q.shape}"

        # Quantization introduces error; require high cosine similarity and a
        # bounded absolute difference for this well-conditioned model.
        assert cosine(b, q) > 0.99, f"cosine too low: {cosine(b, q)}"
        assert np.max(np.abs(b - q)) < 0.5, "quantized output drifted too far"

        bs, qs = base.stat().st_size, quant.stat().st_size
        assert qs < bs, f"expected size reduction, got {qs} >= {bs}"

    print(
        f"PASS: onnx-quantize works (cosine={cosine(b,q):.4f}, "
        f"size reduced {(1 - qs/bs)*100:.1f}%)"
    )


if __name__ == "__main__":
    main()
