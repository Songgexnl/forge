"""ASR inference pipeline: audio -> features -> encoder -> (CTC) decode -> text.

The encoder is an ONNX model mapping features [1, T, F] -> logits [1, T, V].
Decoding defaults to greedy CTC (argmax + collapse repeats + remove blanks).
A separate autoregressive decoder model is optional; when omitted, CTC is used.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Sequence

import numpy as np


def _make_session(model_path: str | Path):
    import onnxruntime as ort

    return ort.InferenceSession(
        str(model_path), providers=["CPUExecutionProvider"]
    )


def load_audio(path: str | Path, target_sr: int = 16000) -> np.ndarray:
    """Load a wav file as float32 mono at target_sr.

    Uses soundfile when available; otherwise falls back to Python's wave
    module for 16-bit PCM wav. No external resampling is performed in the
    fallback — ensure the file is already at target_sr.
    """
    try:
        import soundfile as sf

        audio, sr = sf.read(str(path), dtype="float32")
        if sr != target_sr:
            raise ValueError(
                f"audio sample rate {sr} != target {target_sr}; resample first"
            )
    except ImportError:
        import wave

        with wave.open(str(path), "rb") as wf:
            sr = wf.getframerate()
            if sr != target_sr:
                raise ValueError(f"need {target_sr} Hz, got {sr}")
            raw = wf.readframes(wf.getnframes())
        audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    return audio.astype(np.float32)


def simple_log_mel(audio: np.ndarray, sr: int = 16000, n_mels: int = 80) -> np.ndarray:
    """Minimal log-mel feature extractor (no librosa dependency).

    Good enough to exercise the pipeline. For production, use the exact
    feature extractor the model was trained with.
    """
    n_fft, hop = 512, 160
    if len(audio) < n_fft:
        audio = np.pad(audio, (0, n_fft - len(audio)))
    frames = []
    for i in range(0, len(audio) - n_fft + 1, hop):
        seg = audio[i : i + n_fft] * np.hanning(n_fft)
        spec = np.abs(np.fft.rfft(seg))[: n_fft // 2 + 1]
        mel = spec[:n_mels] if n_mels <= len(spec) else np.pad(spec, (0, n_mels - len(spec)))
        frames.append(np.log(mel + 1e-8))
    feats = np.stack(frames, axis=0)  # [T, n_mels]
    return feats[np.newaxis, :, :].astype(np.float32)  # [1, T, n_mels]


def ctc_greedy_decode(logits: np.ndarray, blank_id: int = 0) -> list[int]:
    """Greedy CTC decode: argmax per frame, collapse repeats, drop blanks."""
    ids = np.argmax(logits, axis=-1).reshape(-1)
    decoded: list[int] = []
    prev = -1
    for tok in ids.tolist():
        if tok != prev and tok != blank_id:
            decoded.append(tok)
        prev = tok
    return decoded


class ASRPipeline:
    def __init__(
        self,
        encoder_path: str | Path,
        decoder_path: str | Path | None = None,
        vocab: Sequence[str] | None = None,
        sample_rate: int = 16000,
        blank_id: int = 0,
        feature_fn: Callable[..., np.ndarray] | None = None,
    ) -> None:
        self.sample_rate = sample_rate
        self.blank_id = blank_id
        self.vocab = list(vocab) if vocab else None
        self.feature_fn = feature_fn or (
            lambda a: simple_log_mel(a, sr=sample_rate)
        )
        self.encoder = _make_session(encoder_path)
        self.enc_in = self.encoder.get_inputs()[0].name
        self.enc_out = self.encoder.get_outputs()[0].name
        self.decoder = _make_session(decoder_path) if decoder_path else None

    def encode(self, features: np.ndarray) -> np.ndarray:
        return self.encoder.run([self.enc_out], {self.enc_in: features})[0]

    def detokenize(self, ids: list[int]) -> str:
        if self.vocab:
            return "".join(self.vocab[i] for i in ids if 0 <= i < len(self.vocab))
        return "".join(chr(32 + (i % 95)) for i in ids)

    def transcribe(self, audio: np.ndarray | str | Path) -> str:
        if isinstance(audio, (str, Path)):
            audio = load_audio(audio, target_sr=self.sample_rate)
        features = self.feature_fn(np.asarray(audio, dtype=np.float32))
        logits = self.encode(features)
        ids = ctc_greedy_decode(logits, blank_id=self.blank_id)
        return self.detokenize(ids)
