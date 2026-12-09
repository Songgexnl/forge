---
name: tts-pipeline
description: Build a text-to-speech inference pipeline (text frontend + acoustic model + vocoder) with ONNX Runtime.
triggers:
  - text to speech
  - tts
  - speech synthesis
  - vocoder
  - mel spectrogram
  - onnx tts
  - piper
dependencies:
  - onnxruntime
  - numpy
  - soundfile  # for wav I/O in examples
version: 0.1.0
---

# tts-pipeline

## When to use

Use this skill when you need to assemble or debug a **text-to-speech (TTS)
inference pipeline** and run it with ONNX Runtime — for example, deploying an
open TTS model locally, wiring acoustic + vocoder models together, or fixing
the classic "the audio sounds like noise / silence / is the wrong length"
bugs that come from mismatched mel-spectrogram parameters.

A TTS pipeline is three stages:

```
text  ──► [text frontend] ──► phoneme/char ids
      ──► [acoustic model]  ──► mel spectrogram   (e.g. FastSpeech2 / VITS flow)
      ──► [vocoder]         ──► audio waveform    (e.g. HiFi-GAN / Vocos)
```

## Procedure

1. **Align mel parameters first.** The acoustic model and vocoder must share
   the exact same `sample_rate`, `n_fft`, `hop_length`, `win_length`,
   `n_mels`, `fmin`, `fmax` and whether the mel is log-scaled. Mismatch here
   is the #1 cause of garbage audio. Write them down once and reuse.
2. **Export each model to ONNX** with the **text length / frame count as a
   dynamic axis** — TTS inputs are variable length.
3. **Build the pipeline**: frontend produces ids → acoustic model produces
   mel → vocoder produces waveform. Use ONNX Runtime `CPUExecutionProvider`
   (or `CUDAExecutionProvider`) consistently.
4. **Verify shapes**: acoustic output mel shape should be `(1, n_mels, T)` or
   `(1, T, n_mels)` matching the vocoder's expected input layout; vocoder
   output length should be `T * hop_length`.
5. **Save / play audio** at the vocoder's native `sample_rate` — resampling
   after synthesis will distort pitch.
6. **For streaming**: run the acoustic model incrementally and feed chunks to
   a streaming vocoder; keep cross-frame cache state between calls.

## Example

```bash
python examples/synthesize_demo.py --acoustic acoustic.onnx --vocoder vocoder.onnx --text "hello world" --out out.wav
```

In code:

```python
from scripts.synthesize import TTSPipeline
pipe = TTSPipeline("acoustic.onnx", "vocoder.onnx", sample_rate=22050)
audio = pipe.synthesize("hello world")   # np.ndarray, shape (N,)
```

## Model selection (open, ONNX-friendly)

| Model | Strength | Notes |
|-------|----------|-------|
| **Piper** | Tiny, fast, ONNX-native, many voices | Best default for local/offline |
| **VITS / Coqui TTS** | End-to-end (acoustic+vocoder in one) | High quality, larger |
| **MeloTTS** | Multilingual | Good for non-English |
| **Vocos / BigVGAN** | Modern vocoders | Replace HiFi-GAN for speed |

## Common pitfalls

- **Mel parameter mismatch** between acoustic and vocoder — verify every
  value above matches before blaming the model.
- **Forgetting dynamic axes** → export works but inference fails on a
  different input length.
- **Wrong tensor layout** — acoustic outputs `(T, n_mels)` but vocoder
  expects `(n_mels, T)`; transpose accordingly.
- **Playing at the wrong sample rate** — audio sounds sped up / slowed down.
  Use the vocoder's sample rate.
- **Clipping** — waveform outside [-1, 1]; scale before saving.
- **Phonemizer / g2p missing** — the frontend silently maps unknown chars to
  a single token, producing mumbling. Validate the id sequence.

## Verification

```bash
pip install onnxruntime numpy
python tests/test_tts_pipeline.py   # prints PASS on success
```
