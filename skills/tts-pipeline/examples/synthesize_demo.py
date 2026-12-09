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

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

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
