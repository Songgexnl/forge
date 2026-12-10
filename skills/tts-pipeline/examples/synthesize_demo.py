"""CLI demo: synthesize speech with a real acoustic + vocoder ONNX pair.

    pip install onnxruntime numpy soundfile
    python examples/synthesize_demo.py \
        --acoustic acoustic.onnx --vocoder vocoder.onnx \
        --text "hello world" --out out.wav
"""

from __future__ import annotations

import argparse
import sys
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

from synthesize import TTSPipeline


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--acoustic", required=True)
    parser.add_argument("--vocoder", required=True)
    parser.add_argument("--text", required=True)
    parser.add_argument("--out", default="out.wav")
    parser.add_argument("--sample-rate", type=int, default=22050)
    args = parser.parse_args()

    pipe = TTSPipeline(args.acoustic, args.vocoder, sample_rate=args.sample_rate)
    audio = pipe.synthesize(args.text)
    try:
        import soundfile as sf

        sf.write(args.out, audio, args.sample_rate)
    except ImportError:
        np.save(args.out.replace(".wav", ".npy"), audio)
        print("soundfile not installed; saved .npy instead", file=sys.stderr)
    print(f"wrote {args.out} ({len(audio)} samples @ {args.sample_rate} Hz)")


if __name__ == "__main__":
    main()
