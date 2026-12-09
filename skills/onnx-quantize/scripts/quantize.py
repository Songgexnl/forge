"""CLI wrapper for ONNX dynamic / static quantization.

Usage:
    python scripts/quantize.py <input.onnx> <output.onnx> --mode dynamic
    python scripts/quantize.py <input.onnx> <output.onnx> --mode static \
        --calibration-dir ./calib_data
"""

from __future__ import annotations

import argparse
from pathlib import Path


def quantize_dynamic(input_path: str, output_path: str) -> None:
    from onnxruntime.quantization import QuantType, quantize_dynamic

    quantize_dynamic(
        input_path,
        output_path,
        weight_type=QuantType.QUInt8,
        per_channel=True,
        reduce_range=False,
    )


def quantize_static(input_path: str, output_path: str, calibration_dir: str) -> None:
    from onnxruntime.quantization import (
        CalibrationDataReader,
        QuantFormat,
        QuantType,
        quantize_static,
    )

    # Minimal calibration reader: loads .npy/.npz files from a directory.
    # In production, subclass CalibrationDataReader with your real data loader.
    class NpyCalibrationReader(CalibrationDataReader):
        def __init__(self, path: Path):
            self.files = sorted(path.glob("*.npy")) + sorted(path.glob("*.npz"))
            self._iter = iter(self.files)

        def get_next(self):
            f = next(self._iter, None)
            if f is None:
                return None
            import numpy as np

            arr = np.load(f)
            if isinstance(arr, np.lib.npyio.NpzFile):
                return {k: arr[k] for k in arr.files}
            return {"input": arr}

    reader = NpyCalibrationReader(Path(calibration_dir))
    quantize_static(
        input_path,
        output_path,
        reader,
        quant_format=QuantFormat.QOperator,
        weight_type=QuantType.QUInt8,
        activation_type=QuantType.QUInt8,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Quantize an ONNX model")
    parser.add_argument("input", help="input .onnx path")
    parser.add_argument("output", help="output .onnx path")
    parser.add_argument(
        "--mode", choices=["dynamic", "static"], default="dynamic"
    )
    parser.add_argument(
        "--calibration-dir", help="dir of .npy/.npz calibration inputs (static)"
    )
    args = parser.parse_args()

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.mode == "dynamic":
        quantize_dynamic(args.input, args.output)
    else:
        if not args.calibration_dir:
            parser.error("--calibration-dir is required for static quantization")
        quantize_static(args.input, args.output, args.calibration_dir)
    print(f"[quantize] wrote {out} ({out.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
