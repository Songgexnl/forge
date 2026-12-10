"""End-to-end verification for the tts-pipeline skill.

Builds two tiny ONNX models with the onnx builder:
  * acoustic: text_ids [1,T] -> Gather embedding -> mel [1,80,T]
  * vocoder:  mel [1,80,T]  -> MatMul upsample   -> audio [1,T*256]
then runs TTSPipeline.synthesize() and checks the output is a valid 1-D
waveform of the expected length. No real model download, runs on CPU.

    python tests/test_tts_pipeline.py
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
import onnxruntime as ort  # noqa: F401  (ensure importable)
from onnx import TensorProto, helper

from synthesize import TTSPipeline

N_MELS = 80
HOP = 256
VOCAB = 256


def _build_acoustic(path: Path) -> None:
    rng = np.random.default_rng(1)
    emb = rng.standard_normal((VOCAB, N_MELS)).astype(np.float32) * 0.01
    ids = helper.make_tensor_value_info("text_ids", TensorProto.INT64, [1, "T"])
    mel = helper.make_tensor_value_info("mel", TensorProto.FLOAT, [1, N_MELS, "T"])
    E = helper.make_tensor("embedding", TensorProto.FLOAT, emb.shape, emb.flatten().tolist())
    gather = helper.make_node("Gather", ["embedding", "text_ids"], ["g"], axis=0)
    # gather output [1,T,80] -> transpose to [1,80,T]
    trans = helper.make_node("Transpose", ["g"], ["mel"], perm=[0, 2, 1])
    graph = helper.make_graph([gather, trans], "acoustic", [ids], [mel], [E])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, str(path))


def _build_vocoder(path: Path) -> None:
    rng = np.random.default_rng(2)
    w = rng.standard_normal((N_MELS, HOP)).astype(np.float32) * 0.01
    mel_in = helper.make_tensor_value_info("mel", TensorProto.FLOAT, [1, N_MELS, "T"])
    audio = helper.make_tensor_value_info("audio", TensorProto.FLOAT, [1, "T2"])
    W = helper.make_tensor("W", TensorProto.FLOAT, w.shape, w.flatten().tolist())
    # [1,80,T] -> [1,T,80]
    trans = helper.make_node("Transpose", ["mel"], ["mt"], perm=[0, 2, 1])
    # [1,T,80] x [80,256] -> [1,T,256]
    mm = helper.make_node("MatMul", ["mt", "W"], ["frames"])
    # [1,T,256] -> [1,T*256]
    flat = helper.make_node("Flatten", ["frames"], ["audio"], axis=1)
    graph = helper.make_graph([trans, mm, flat], "vocoder", [mel_in], [audio], [W])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, str(path))


def main() -> None:
    text = "hello"
    T = len(text)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        ac, voc = tmp / "ac.onnx", tmp / "voc.onnx"
        _build_acoustic(ac)
        _build_vocoder(voc)

        pipe = TTSPipeline(ac, voc, sample_rate=22050)
        audio = pipe.synthesize(text)

    assert audio.ndim == 1, f"expected 1-D waveform, got shape {audio.shape}"
    expected = T * HOP
    assert audio.size == expected, (
        f"expected {expected} samples (T*hop), got {audio.size}"
    )
    assert np.any(audio != 0), "audio is all zeros"
    assert audio.min() >= -1.0 - 1e-6 and audio.max() <= 1.0 + 1e-6, "audio out of range"

    print(
        f"PASS: tts-pipeline produced {audio.size} samples "
        f"(T={T}, hop={HOP}), range [{audio.min():.3f}, {audio.max():.3f}]"
    )


if __name__ == "__main__":
    main()
