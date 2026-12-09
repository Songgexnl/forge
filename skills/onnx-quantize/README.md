# onnx-quantize

Shrink and speed up ONNX models with int8 quantization, then verify the
accuracy/size trade-off — the standard step before CPU/edge deployment.

## Install

```bash
pip install onnx onnxruntime numpy
```

## Quick start

```bash
# Dynamic quantization (weights → int8, activations quantized at runtime)
python scripts/quantize.py model.onnx model_int8.onnx --mode dynamic

# Compare outputs + report size reduction
python scripts/compare_accuracy.py model.onnx model_int8.onnx --inputs data.npz
```

## When to choose which mode

| Mode | Needs calibration data | Accuracy | Effort | Best for |
|------|------------------------|----------|--------|----------|
| Dynamic | No | Good | Low | First try, CNNs, transformers |
| Static | Yes (small set) | Better | Medium | Accuracy-sensitive, edge |

## Files

| Path | Purpose |
|------|---------|
| `SKILL.md` | Agent-facing instructions |
| `scripts/quantize.py` | CLI wrapper for dynamic/static quantization |
| `scripts/compare_accuracy.py` | Baseline-vs-quantized output diff + size report |
| `examples/` | Usage snippets |
| `tests/test_quantize.py` | CPU-only verification (builds a tiny model, quantizes, checks) |
