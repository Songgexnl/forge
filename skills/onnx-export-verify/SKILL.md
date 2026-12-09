---
name: onnx-export-verify
description: Export a PyTorch model to ONNX and verify numerical correctness against the original model.
triggers:
  - export onnx
  - pytorch to onnx
  - verify onnx
  - onnx correctness
  - check onnx output
dependencies:
  - torch
  - onnx
  - onnxruntime
  - numpy
version: 0.1.0
---

# onnx-export-verify

## When to use

Use this skill when you need to export a trained PyTorch model to ONNX for
deployment (cross-framework serving, ONNX Runtime, mobile/edge) and you must
**prove the exported model produces the same outputs** as the original. This
is the safety net before shipping a model to production.

## Procedure

1. **Put the model in eval mode** and disable gradients. Dropout / BatchNorm
   behave differently in train mode and will cause mismatches.
2. **Prepare a representative input** with the correct dtype and shape. If
   dimensions vary at runtime (batch, sequence length), declare them as
   **dynamic axes**.
3. **Export** with `torch.onnx.export`, setting `input_names`,
   `output_names`, `dynamic_axes` and a recent `opset_version` (>= 17).
4. **Validate the graph** with `onnx.checker.check_model`.
5. **Run both models** on the identical input: the PyTorch model and an
   `onnxruntime.InferenceSession`.
6. **Compare numerically** with `numpy.allclose(rtol=1e-5, atol=1e-6)` for
   fp32 (loosen for fp16/quantized). Fail loudly on mismatch.
7. If mismatched, see *Common pitfalls* below.

## Example

```bash
# Build a tiny PyTorch model and export + verify it
python examples/simple_model.py
```

The full verification logic is reusable from `scripts/verify_correctness.py`:

```python
from scripts.verify_correctness import verify_onnx_vs_reference
verify_onnx_vs_reference("model.onnx", {"input": x_np}, ref_outputs)
```

## Common pitfalls

- **Forgetting `model.eval()`** — the #1 cause of "my ONNX output is wrong".
- **Wrong dynamic axes** — a dimension marked dynamic that should be fixed
  (or vice versa) breaks `Reshape` / `Gather` at runtime.
- **Stale `opset_version`** — newer ops (e.g. `LayerNormalization`,
  `GroupNormalization`) require opset >= 17/18. Export with the highest
  version your runtime supports.
- **dtype mismatch** — PyTorch defaults to fp32 but if your input is fp64
  or fp16 the ONNX graph may cast unexpectedly. Cast explicitly.
- **Custom / unsupported ops** — `torch.onnx.export` may silently trace a
  fallback or fail at runtime. Run `check_model` and test the session.
- **Graph optimizations change numerics** — ONNX Runtime fuses ops which can
  introduce tiny differences. For a strict baseline comparison, disable
  graph optimizations
  (`SessionOptions.graph_optimization_level = ORT_DISABLE_ALL`).

## Verification

```bash
pip install onnx onnxruntime numpy
python tests/test_export_verify.py   # prints PASS on success
```
