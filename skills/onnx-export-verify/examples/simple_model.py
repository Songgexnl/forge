"""End-to-end demo: build a tiny PyTorch model, export to ONNX, verify.

Requires torch. Run:
    pip install torch onnx onnxruntime numpy
    python examples/simple_model.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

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

import torch
import torch.nn as nn

from export_onnx import export_onnx
from verify_correctness import verify_onnx_vs_reference


class TinyNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(4, 3)
        self.act = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.fc(x))


def main() -> None:
    model = TinyNet().eval()
    x = torch.randn(2, 4)
    out_path = Path(__file__).resolve().parent / "tiny_net.onnx"

    export_onnx(
        model,
        (x,),
        out_path,
        input_names=["x"],
        output_names=["y"],
        dynamic_axes={"x": {0: "batch"}, "y": {0: "batch"}},
    )

    with torch.no_grad():
        ref = model(x).numpy()
    verify_onnx_vs_reference(out_path, {"x": x.numpy()}, {"y": ref})
    print("simple_model: export + verify OK ->", out_path)


if __name__ == "__main__":
    main()
