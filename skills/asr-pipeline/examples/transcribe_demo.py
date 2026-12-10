"""CLI demo: transcribe an audio file with a real ONNX ASR encoder.

    pip install onnxruntime numpy soundfile
    python examples/transcribe_demo.py --encoder encoder.onnx --audio clip.wav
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
