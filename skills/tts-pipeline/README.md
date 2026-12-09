# tts-pipeline

Assemble and run a **text-to-speech inference pipeline** (text frontend →
acoustic model → vocoder) with ONNX Runtime. The skill focuses on the
**integration and correctness** of the pipeline — mel parameter alignment,
dynamic axes, shape checks — which is where most TTS deployment bugs hide.

## Install

```bash
pip install onnxruntime numpy soundfile
```

(`tests/` only needs `onnxruntime`, `numpy`, `onnx`.)

## Quick start

```bash
# End-to-end with two real ONNX models (acoustic + vocoder)
python examples/synthesize_demo.py --acoustic acoustic.onnx --vocoder vocoder.onnx --text "hello world" --out out.wav

# Verify the pipeline logic on CPU with synthetic models (no model download)
python tests/test_tts_pipeline.py
```

## Why this skill

Open TTS models ship as separate acoustic + vocoder checkpoints. Wiring them
correctly requires matching mel-spectrogram parameters, declaring dynamic
axes, and checking tensor layouts — this skill codifies that checklist so the
agent gets it right the first time.

## Files

| Path | Purpose |
|------|---------|
| `SKILL.md` | Agent-facing instructions |
| `scripts/synthesize.py` | `TTSPipeline` class orchestrating frontend → acoustic → vocoder |
| `examples/synthesize_demo.py` | CLI demo loading real ONNX models |
| `tests/test_tts_pipeline.py` | CPU-only end-to-end check with synthetic models |
