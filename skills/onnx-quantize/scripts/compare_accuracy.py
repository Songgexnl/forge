"""Compare a baseline ONNX model against a quantized one.

Reports output difference (max abs / cosine similarity) and file size
reduction. Inputs are read from an .npz file (arrays named by model input).

Usage:
    python scripts/compare_accuracy.py baseline.onnx quantized.onnx --inputs data.npz
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def _session(model_path: str):
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    return ort.InferenceSession(
        model_path, sess_options=so, providers=["CPUExecutionProvider"]
    )


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a.flatten(), b.flatten()
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0:
        return 1.0 if np.array_equal(a, b) else 0.0
    return float(np.dot(a, b) / denom)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline")
    parser.add_argument("quantized")
    parser.add_argument(
        "--inputs", required=True, help=".npz file with model input arrays"
    )
    args = parser.parse_args()

    data = np.load(args.inputs)
    feed = {k: data[k] for k in data.files}

    base = _session(args.baseline)
    quant = _session(args.quantized)
    base_out = dict(zip([o.name for o in base.get_outputs()], base.run(None, feed)))
    quant_out = dict(
        zip([o.name for o in quant.get_outputs()], quant.run(None, feed))
    )

    print("Output comparison:")
    for name in base_out:
        b, q = base_out[name], quant_out[name]
        print(
            f"  {name}: max_abs_diff={np.max(np.abs(b - q)):.3e}  "
            f"cosine={cosine(b, q):.6f}"
        )

    bs = Path(args.baseline).stat().st_size
    qs = Path(args.quantized).stat().st_size
    print(
        f"Size: baseline={bs/1e6:.2f}MB  quantized={qs/1e6:.2f}MB  "
        f"reduction={(1 - qs / bs) * 100:.1f}%"
    )


if __name__ == "__main__":
    main()
