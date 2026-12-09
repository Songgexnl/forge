# onnx-export-verify

Export a PyTorch model to ONNX and **prove** the exported model matches the
original numerically — the essential pre-deployment regression check.

## Install

```bash
pip install torch onnx onnxruntime numpy
```

(`tests/` only needs `onnx`, `onnxruntime`, `numpy` — no torch required.)

## Quick start

```bash
# 1. Export a tiny model and verify it (uses torch)
python examples/simple_model.py

# 2. Run the self-contained verification (no torch needed)
python tests/test_export_verify.py
```

## Use the verifier on your own model

```python
import numpy as np
from scripts.verify_correctness import verify_onnx_vs_reference

# reference outputs produced by your original framework
ref = {"output": original_model_output_np}
verify_onnx_vs_reference("model.onnx", {"input": input_np}, ref)
```

## Files

| Path | Purpose |
|------|---------|
| `SKILL.md` | Agent-facing instructions |
| `scripts/export_onnx.py` | `torch.onnx.export` wrapper with sane defaults |
| `scripts/verify_correctness.py` | Reusable ONNX-vs-reference numeric checker |
| `examples/simple_model.py` | End-to-end export + verify demo (needs torch) |
| `tests/test_export_verify.py` | CPU-only, torch-free verification of the checker |
