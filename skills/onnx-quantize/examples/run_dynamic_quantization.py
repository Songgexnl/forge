"""Example: build a small model, quantize it dynamically, compare outputs.

    pip install onnx onnxruntime numpy
    python examples/run_dynamic_quantization.py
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

from compare_accuracy import cosine


def build_model(path: Path) -> None:
    rng = np.random.default_rng(0)
    w = rng.standard_normal((128, 128)).astype(np.float32)
    X = helper.make_tensor_value_info("x", TensorProto.FLOAT, [None, 128])
    Y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [None, 128])
    W = helper.make_tensor("W", TensorProto.FLOAT, w.shape, w.flatten().tolist())
    matmul = helper.make_node("MatMul", ["x", "W"], ["y"])
    graph = helper.make_graph([matmul], "qdemo", [X], [Y], [W])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.save(model, str(path))


def main() -> None:
    import onnxruntime as ort
    from onnxruntime.quantization import QuantType, quantize_dynamic

    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp) / "base.onnx"
        quant = Path(tmp) / "quant.onnx"
        build_model(base)
        quantize_dynamic(str(base), str(quant), weight_type=QuantType.QUInt8)

        x = np.random.default_rng(1).standard_normal((4, 128)).astype(np.float32)
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        b = ort.InferenceSession(str(base), sess_options=so).run(None, {"x": x})[0]
        q = ort.InferenceSession(str(quant), sess_options=so).run(None, {"x": x})[0]
        print(
            f"max_abs_diff={np.max(np.abs(b - q)):.3e}  cosine={cosine(b, q):.6f}"
        )
        print(
            f"size base={base.stat().st_size}  quant={quant.stat().st_size}  "
            f"reduction={(1 - quant.stat().st_size / base.stat().st_size) * 100:.1f}%"
        )


if __name__ == "__main__":
    main()
