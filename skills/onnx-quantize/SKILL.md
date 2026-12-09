---
name: onnx-quantize
description: Quantize an ONNX model (dynamic/static) and compare accuracy and size against the baseline.
triggers:
  - quantize onnx
  - int8 quantization
  - model compression
  - optimize inference
  - static quantization
  - calibration
dependencies:
  - onnx
  - onnxruntime
  - numpy
version: 0.1.0
---

# onnx-quantize

## When to use

Use this skill when you need to shrink an ONNX model and speed up CPU/mobile
inference while keeping accuracy acceptable. Quantization converts fp32
weights (and activations) to int8, typically cutting model size by ~4x and
improving latency on CPU — essential for edge deployment and cost reduction.

## Procedure

1. **Pick a quantization mode**:
   - **Dynamic** (`quantize_dynamic`): weights are pre-quantized to int8;
     activations are quantized on the fly at runtime. No calibration data
     needed. Best first step, lowest effort.
   - **Static** (`quantize_static`): both weights and activations are
     quantized offline using a small **calibration dataset**. Better
     accuracy; requires representative input data.
2. **Run quantization** — always keep the original fp32 model as the
   baseline.
3. **Verify the model loads** and produces outputs (shape/dtype preserved).
4. **Compare accuracy** on a holdout set: report max abs diff, cosine
   similarity, and (for classifiers) top-1 accuracy delta.
5. **Compare size & speed**: file size reduction and latency on the target
   device.
6. **Iterate**: if accuracy drops too far, try static quantization, a higher
   accuracy configuration, or skip quantizing sensitive layers.

## Example

```bash
# Dynamic quantization (no calibration data needed)
python scripts/quantize.py model.onnx model_int8.onnx --mode dynamic

# Compare outputs, accuracy delta, and size reduction
python scripts/compare_accuracy.py model.onnx model_int8.onnx --inputs sample.npz
```

## Common pitfalls

- **Quantizing ops that don't support it** — ONNX Runtime skips unsupported
  ops (e.g. some LayerNorm variants); the model still runs but those layers
  stay fp32. Check the produced graph.
- **Forgetting to calibrate with representative data** — static quantization
  with out-of-distribution calibration data destroys accuracy.
- **Comparing on the wrong inputs** — always use the *same* inputs for the
  baseline and quantized model, and disable graph optimizations for a clean
  numeric diff.
- **opset / shape errors** — quantization requires a valid, optimized graph.
  Run `onnxruntime.quantization.shape_inference` first if you hit shape
  inference errors.
- **Over-optimizing accuracy** — a 0.1% accuracy drop for 4x size reduction
  and 2x speedup is usually a great trade; measure on real metrics.

## Verification

```bash
pip install onnx onnxruntime numpy
python tests/test_quantize.py   # prints PASS on success
```
