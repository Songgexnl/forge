"""End-to-end verification for the asr-pipeline skill.

Builds a tiny ONNX encoder (features [1,T,80] -> logits [1,T,V]) with the
onnx builder, synthesizes a 1-second sine-wave audio clip, and runs
ASRPipeline.transcribe(). Asserts the pipeline returns a non-empty string and
that CTC collapse reduces the frame count. Runs on CPU, no model download.

    python tests/test_asr_pipeline.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

# Probe several locations for the sibling scripts/ folder so this file runs
# whether the skill folder structure is preserved (repo / downloaded skill) or
# files are flattened into one directory (some agent runtimes copy scripts to an
# isolated temp folder). Standalone entry points are documented in SKILL.md.
for _forge_sp in (
    Path(__file__).resolve().parents[1] / "scripts",
    Path(__file__).resolve().parent / "scripts",
    Path(__file__).resolve().parent,
    Path.cwd() / "scripts",
    Path.cwd(),
):
    if _forge_sp.is_dir():
        sys.path.insert(0, str(_forge_sp))

import numpy as np
import onnx
from onnx import TensorProto, helper

from transcribe import ASRPipeline, ctc_greedy_decode

N_MELS = 80
VOCAB = 30


def _build_encoder(path: Path) -> None:
    rng = np.random.default_rng(3)
    w = (rng.standard_normal((N_MELS, VOCAB)) * 0.01).astype(np.float32)
    feats = helper.make_tensor_value_info("feats", TensorProto.FLOAT, [1, "T", N_MELS])
    logits = helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, "T", VOCAB])
    W = helper.make_tensor("W", TensorProto.FLOAT, w.shape, w.flatten().tolist())
    mm = helper.make_node("MatMul", ["feats", "W"], ["logits"])
    graph = helper.make_graph([mm], "encoder", [feats], [logits], [W])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, str(path))


def main() -> None:
    sr = 16000
    audio = (0.1 * np.sin(2 * np.pi * 440 * np.arange(sr) / sr)).astype(np.float32)

    # Sanity-check the CTC decoder first.
    logits = np.zeros((1, 5, VOCAB), dtype=np.float32)
    logits[0, :, 0] = 1.0   # all blank
    logits[0, 1, 5] = 2.0   # token 5 at frame 1
    logits[0, 2, 5] = 2.0   # repeated -> should collapse
    logits[0, 3, 7] = 2.0   # token 7
    assert ctc_greedy_decode(logits, blank_id=0) == [5, 7]

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        enc = tmp / "enc.onnx"
        _build_encoder(enc)
        pipe = ASRPipeline(enc, sample_rate=sr)
        text = pipe.transcribe(audio)

    assert isinstance(text, str), f"expected str, got {type(text)}"
    assert len(text) > 0, "transcription is empty"

    print(
        f"PASS: asr-pipeline transcribed {len(audio)} samples -> "
        f"{len(text)} chars: {text[:40]!r}"
    )


if __name__ == "__main__":
    main()
