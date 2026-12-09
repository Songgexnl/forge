"""CLI demo: transcribe an audio file with a real ONNX ASR encoder.

    pip install onnxruntime numpy soundfile
    python examples/transcribe_demo.py --encoder encoder.onnx --audio clip.wav
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from transcribe import ASRPipeline


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--encoder", required=True)
    parser.add_argument("--audio", required=True)
    parser.add_argument("--sample-rate", type=int, default=16000)
    args = parser.parse_args()

    pipe = ASRPipeline(args.encoder, sample_rate=args.sample_rate)
    text = pipe.transcribe(args.audio)
    print(text)


if __name__ == "__main__":
    main()
