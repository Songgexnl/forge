"""Profile an ONNX Runtime model: warmup, timed runs, op-level aggregation.

Usage:
    python scripts/profile.py model.onnx --inputs data.npz --runs 50 --top 10
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class ProfileStats:
    total_ms: float
    median_ms: float
    per_op_ms: dict[str, float] = field(default_factory=dict)
    profile_file: str = ""
    n_runs: int = 0

    def print_report(self, top_n: int = 10) -> None:
        print(f"Total latency : {self.total_ms:.2f} ms  "
              f"({self.n_runs} runs, median {self.median_ms:.2f} ms)")
        if not self.per_op_ms:
            print("(no per-op data in profile)")
            return
        total = sum(self.per_op_ms.values()) or 1.0
        ranked = sorted(self.per_op_ms.items(), key=lambda kv: kv[1], reverse=True)
        print("Top operators by total duration:")
        for op, dur in ranked[:top_n]:
            print(f"  {op:<14} {dur:>7.2f} ms  ({dur / total * 100:>5.1f}%)")


def _make_session(model_path: str | Path, intra_op_threads: int | None,
                  enable_profile: bool, profile_prefix: str):
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if intra_op_threads is not None:
        so.intra_op_num_threads = intra_op_threads
    if enable_profile:
        so.enable_profiling = True
        so.profile_file_prefix = profile_prefix
    return ort.InferenceSession(
        str(model_path), sess_options=so, providers=["CPUExecutionProvider"]
    )


def _aggregate_profile(profile_file: str) -> dict[str, float]:
    per_op: dict[str, float] = defaultdict(float)
    try:
        with open(profile_file, encoding="utf-8") as fh:
            events = json.load(fh)
    except (OSError, json.JSONDecodeError):
        return per_op
    for ev in events:
        if ev.get("cat") != "Node":
            continue
        op = (ev.get("args") or {}).get("op_name") or ev.get("name")
        dur = ev.get("dur")
        if op and isinstance(dur, (int, float)):
            per_op[op] += dur / 1000.0  # microseconds -> ms
    return dict(per_op)


def profile_model(
    model_path: str | Path,
    inputs: dict[str, np.ndarray],
    n_warmup: int = 5,
    n_runs: int = 20,
    intra_op_threads: int | None = None,
    profile_prefix: str = "forge_profile",
) -> ProfileStats:
    """Profile a model and return per-op latency stats.

    Args:
        model_path: ONNX model.
        inputs: feed dict (name -> ndarray).
        n_warmup: untimed warmup runs.
        n_runs: timed runs.
        intra_op_threads: optional thread count to test.
        profile_prefix: prefix for the generated profile JSON.
    """
    feed = {k: np.ascontiguousarray(v) for k, v in inputs.items()}
    session = _make_session(
        model_path, intra_op_threads, enable_profile=True,
        profile_prefix=profile_prefix,
    )
    out_names = [o.name for o in session.get_outputs()]
    for _ in range(n_warmup):
        session.run(out_names, feed)

    latencies: list[float] = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        session.run(out_names, feed)
        latencies.append((time.perf_counter() - t0) * 1000.0)

    profile_file = session.end_profiling()
    per_op = _aggregate_profile(profile_file)
    latencies.sort()
    median = latencies[len(latencies) // 2]
    return ProfileStats(
        total_ms=sum(latencies) / len(latencies),
        median_ms=median,
        per_op_ms=per_op,
        profile_file=profile_file,
        n_runs=n_runs,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile an ONNX model")
    parser.add_argument("model")
    parser.add_argument("--inputs", required=True, help=".npz with input arrays")
    parser.add_argument("--runs", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--top", type=int, default=10)
    parser.add_argument("--threads", type=int, default=None)
    args = parser.parse_args()

    data = np.load(args.inputs)
    inputs = {k: data[k] for k in data.files}
    stats = profile_model(
        args.model, inputs, n_warmup=args.warmup, n_runs=args.runs,
        intra_op_threads=args.threads,
    )
    stats.print_report(top_n=args.top)


if __name__ == "__main__":
    main()
