"""TTS inference pipeline: text frontend -> acoustic model -> vocoder.

The pipeline is model-agnostic: provide any two ONNX models whose I/O
contracts match (acoustic: ids -> mel; vocoder: mel -> waveform). A tiny
character-based frontend is included for demonstration; swap in a real
phonemizer/g2p for production.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np


def _make_session(model_path: str | Path):
    import onnxruntime as ort

    return ort.InferenceSession(
        str(model_path), providers=["CPUExecutionProvider"]
    )


def default_text_to_ids(text: str, vocab_size: int = 256) -> np.ndarray:
    """Trivial character -> id frontend for demos.

    Replace with a phonemizer (e.g. phonemizer / gruut) for real TTS.
    """
    ids = np.array(
        [[ord(c) % vocab_size for c in text.lower()]], dtype=np.int64
    )
    return ids


class TTSPipeline:
    """Orchestrate text -> ids -> mel -> audio with ONNX Runtime.

    Args:
        acoustic_path: ONNX acoustic model (input ids, output mel).
        vocoder_path: ONNX vocoder (input mel, output waveform).
        sample_rate: vocoder output sample rate.
        text_to_ids: optional frontend function (text -> ids ndarray).
        acoustic_input_name / output_name: override I/O tensor names.
        vocoder_input_name / output_name: override I/O tensor names.
    """

    def __init__(
        self,
        acoustic_path: str | Path,
        vocoder_path: str | Path,
        sample_rate: int = 22050,
        text_to_ids: Callable[[str], np.ndarray] | None = None,
        acoustic_input_name: str | None = None,
        acoustic_output_name: str | None = None,
        vocoder_input_name: str | None = None,
        vocoder_output_name: str | None = None,
    ) -> None:
        self.sample_rate = sample_rate
        self._text_to_ids = text_to_ids or default_text_to_ids
        self.acoustic = _make_session(acoustic_path)
        self.vocoder = _make_session(vocoder_path)
        self.ac_in = acoustic_input_name or self.acoustic.get_inputs()[0].name
        self.ac_out = acoustic_output_name or self.acoustic.get_outputs()[0].name
        self.voc_in = vocoder_input_name or self.vocoder.get_inputs()[0].name
        self.voc_out = vocoder_output_name or self.vocoder.get_outputs()[0].name

    def text_to_ids(self, text: str) -> np.ndarray:
        return self._text_to_ids(text)

    def ids_to_mel(self, ids: np.ndarray) -> np.ndarray:
        return self.acoustic.run([self.ac_out], {self.ac_in: ids})[0]

    def mel_to_audio(self, mel: np.ndarray) -> np.ndarray:
        return self.vocoder.run([self.voc_out], {self.voc_in: mel})[0]

    def synthesize(self, text: str) -> np.ndarray:
        """Return a 1-D float32 waveform in [-1, 1] at ``self.sample_rate``."""
        ids = self.text_to_ids(text)
        mel = self.ids_to_mel(ids)
        audio = self.mel_to_audio(mel)
        audio = np.asarray(audio).reshape(-1).astype(np.float32)
        peak = float(np.max(np.abs(audio))) if audio.size else 0.0
        if peak > 1.0:
            audio = audio / peak
        return audio
