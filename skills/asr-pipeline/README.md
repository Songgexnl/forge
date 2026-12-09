# asr-pipeline

Assemble and run an **automatic speech recognition (ASR) inference pipeline**
(audio → features → encoder → decoder → text) with ONNX Runtime. The skill
codifies the feature-contract and decoding checklist that determines whether
transcription actually works.

## Install

```bash
pip install onnxruntime numpy soundfile
```

(`tests/` only needs `onnxruntime`, `numpy`, `onnx`.)

## Quick start

```bash
python examples/transcribe_demo.py --encoder encoder.onnx --audio clip.wav
python tests/test_asr_pipeline.py
```

## Why this skill

Open ASR models (Whisper, Paraformer, Conformer) are split across an encoder,
an optional decoder, and a tokenizer. Getting them to run correctly requires
an exact feature-extraction contract and proper CTC/RNN-T decoding — this
skill turns that into a repeatable pipeline.

## Files

| Path | Purpose |
|------|---------|
| `SKILL.md` | Agent-facing instructions |
| `scripts/transcribe.py` | `ASRPipeline` (load audio → features → encoder → CTC decode → text) |
| `examples/transcribe_demo.py` | CLI demo loading a real ONNX encoder |
| `tests/test_asr_pipeline.py` | CPU-only end-to-end check with a synthetic model |
