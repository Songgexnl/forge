"""Thin wrapper around ``torch.onnx.export`` with safe defaults.

This script is intentionally a *library* the agent can call. It requires
``torch`` (declared in the skill dependencies). The test suite does NOT use
torch, so the skill is verifiable in a minimal environment.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any


def export_onnx(
    model: Any,
    args: Any,
    output_path: str | Path,
    input_names: list[str],
    output_names: list[str],
    dynamic_axes: dict[str, dict[int, str]] | None = None,
    opset_version: int = 17,
) -> Path:
    """Export a PyTorch model to ONNX with validation.

    Args:
        model: torch.nn.Module (must be in eval mode by the caller).
        args: example input(s) for tracing.
        output_path: where to write the .onnx file.
        input_names / output_names: graph I/O names.
        dynamic_axes: optional dynamic axis mapping.
        opset_version: ONNX opset (>= 17 recommended).

    Returns:
        Path to the written ONNX model.
    """
    import onnx
    import torch

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    torch.onnx.export(
        model,
        args,
        str(output_path),
        input_names=input_names,
        output_names=output_names,
        dynamic_axes=dynamic_axes,
        opset_version=opset_version,
        do_constant_folding=True,
    )
    # Validate the produced graph.
    onnx_model = onnx.load(str(output_path))
    onnx.checker.check_model(onnx_model)
    return output_path
