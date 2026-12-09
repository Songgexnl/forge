---
name: asr-pipeline
description: Build an automatic speech recognition inference pipeline (feature extraction + encoder + decoder) with ONNX Runtime.
triggers:
  - speech to text
  - asr
  - transcription
  - whisper
  - speech recognition
  - fbank
  - streaming asr
dependencies:
  - onnxruntime
  - numpy
  - soundfile
version: 0.1.0
---

# asr-pipeline

## When to use

Use this skill when you need to assemble or debug an **automatic speech
recognition (ASR) inference pipeline** and run it with ONNX Runtime —
deploying a model locally, wiring feature extraction + encoder + decoder, or
fixing accuracy/throughput issues in streaming transcription.

An ASR pipeline is:

```
audio waveform
  ──► [feature extractor] ──► log-mel / FBANK frames   (e.g. 80-dim, 10ms hop)
  ──► [encoder]            ──► per-frame hidden states (e.g. Conformer)
  ──► [decoder]            ──► token ids               (CTC / RNN-T / attention)
  ──► [detokenizer]        ──► text
```

## Procedure

1. **Fix the feature contract.** Sample rate (usually 16 kHz), frame size
   (25 ms), hop (10 ms), `n_mels` (80), and whether features are normalized
   (CMVN) must match what the encoder was trained on. A 1-sample offset or a
   missing log causes large accuracy drops.
2. **Resample input to 16 kHz** if it isn't already — most open ASR models
   expect 16 kHz mono.
3. **Extract features** (log-mel filterbank) with the exact training config.
4. **Run the encoder** (ONNX Runtime). For streaming, feed chunks and carry
   convolutional cache / attention state between calls.
5. **Decode**:
   - **CTC**: greedy argmax per frame, then collapse repeats and blanks.
   - **RNN-T / attention**: autoregressive decoder loop with a beam search.
6. **Detokenize** ids → text, applying the model's BPE/SentencePiece vocab.
7. **Optional VAD**: gate the encoder with a voice-activity detector to skip
   silence and cut latency/cost.

## Example

```bash
python examples/transcribe_demo.py --encoder encoder.onnx --decoder decoder.onnx --audio clip.wav
```

In code:

```python
from scripts.transcribe import ASRPipeline
pipe = ASRPipeline("encoder.onnx", "decoder.onnx")
text = pipe.transcribe("clip.wav")
```

## Model selection (open, ONNX-friendly)

| Model | Strength | Notes |
|-------|----------|-------|
| **Whisper** | Multilingual, robust | Larger; export encoder/decoder separately |
| **Paraformer (FunASR)** | Non-autoregressive, fast | Great for Chinese |
| **Conformer (NeMo/WeNet)** | Streaming-friendly | Good for real-time |
| **Vosk** | Tiny, offline | Limited languages |

## Common pitfalls

- **Wrong sample rate** — feeding 44.1 kHz audio to a 16 kHz model produces
  silence or gibberish. Always resample.
- **Feature mismatch** — `n_mels`, hop, log scale, CMVN must match training.
  This is the most common silent failure.
- **CTC collapse bug** — forgetting to merge repeated tokens / remove blanks
  yields duplicated characters.
- **Streaming state not carried** — each chunk is transcribed independently,
  causing word breaks at chunk boundaries. Keep the cache tensor.
- **Feeding float64** — ONNX Runtime cast warnings; cast audio to fp32.
- **Tokenizer mismatch** — using a different BPE vocab than training maps
  ids to garbage text.

## Verification

```bash
pip install onnxruntime numpy onnx
python tests/test_asr_pipeline.py   # prints PASS on success
```
