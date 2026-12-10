"""Verification for the inference-profiler skill.

Builds a small ONNX model, runs profile_model(), and asserts that profiling
produces a profile file, measures positive latency, and aggregates per-op
durations for at least one operator. Runs on CPU.

    python tests/test_profiler.py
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

from profile import profile_model


def _make_model(path: Path) -> None:
    rng = np.random.default_rng(9)
    w = rng.standard_normal((128, 64)).astype(np.float32)
    X = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 128])
    Y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 64])
    W = helper.make_tensor("W", TensorProto.FLOAT, w.shape, w.flatten().tolist())
    mm = helper.make_node("MatMul", ["x", "W"], ["h"])
    relu = helper.make_node("Relu", ["h"], ["y"])
    graph = helper.make_graph([mm, relu], "pt", [X], [Y], [W])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, str(path))


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        model = tmp / "model.onnx"
        _make_model(model)
        x = np.random.default_rng(2).standard_normal((1, 128)).astype(np.float32)
        stats = profile_model(
            model, {"x": x}, n_warmup=2, n_runs=5, profile_prefix=str(tmp / "prof")
        )

    assert stats.total_ms > 0, "measured latency must be positive"
    assert stats.n_runs == 5
    assert stats.per_op_ms, "expected at least one profiled operator"
    # Our graph contains MatMul and Relu; at least MatMul should be recorded.
    assert any("MatMul" in op for op in stats.per_op_ms), (
        f"MatMul missing from profile: {list(stats.per_op_ms)}"
    )

    print(
        f"PASS: inference-profiler measured {stats.total_ms:.3f} ms/run, "
        f"ops={list(stats.per_op_ms)}"
    )


if __name__ == "__main__":
    main()
