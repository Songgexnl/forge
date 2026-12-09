"""Reusable numeric verification: ONNX Runtime outputs vs reference outputs.

Reference outputs typically come from the original PyTorch / TF / JAX model.
The checker runs ONNX Runtime on CPU with optimizations disabled for a strict
baseline, then compares with ``numpy.allclose``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Mapping

import numpy as np


def _load_session(model_path: str | Path):
    import onnxruntime as ort

    so = ort.SessionOptions()
    # Disable optimizations for a strict, reproducible baseline comparison.
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    return ort.InferenceSession(
        str(model_path), sess_options=so, providers=["CPUExecutionProvider"]
    )


def verify_onnx_vs_reference(
    model_path: str | Path,
    inputs: Mapping[str, np.ndarray],
    reference: Mapping[str, np.ndarray],
    rtol: float = 1e-5,
    atol: float = 1e-6,
) -> dict[str, bool]:
    """Compare ONNX Runtime outputs against reference outputs.

    Args:
        model_path: path to the .onnx file.
        inputs: mapping of input name -> numpy array.
        reference: mapping of output name -> expected numpy array.
        rtol/atol: tolerances forwarded to numpy.allclose.

    Returns:
        mapping of output name -> bool (True = matches within tolerance).

    Raises:
        AssertionError: if any output mismatches.
    """
    session = _load_session(model_path)
    feed = {k: np.ascontiguousarray(v) for k, v in inputs.items()}
    results = session.run(None, feed)
    # Map results back to output names declared by the session.
    out_names = [o.name for o in session.get_outputs()]
    actual = dict(zip(out_names, results))

    report: dict[str, bool] = {}
    for name, ref in reference.items():
        if name not in actual:
            raise KeyError(
                f"output '{name}' not produced by model; got {list(actual)}"
            )
        ok = np.allclose(actual[name], np.asarray(ref), rtol=rtol, atol=atol)
        report[name] = bool(ok)
        if not ok:
            diff = float(np.max(np.abs(actual[name] - np.asarray(ref))))
            raise AssertionError(
                f"output '{name}' mismatch: max abs diff = {diff:.2e} "
                f"(rtol={rtol}, atol={atol})"
            )
    return report
