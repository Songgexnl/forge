# inference-profiler

Find **where** ONNX Runtime inference time goes — operator-level breakdown,
thread tuning, and graph-optimization checks — so you optimize what actually
matters instead of guessing.

## Install

```bash
pip install onnxruntime numpy onnx
```

## Quick start

```bash
python scripts/profile.py model.onnx --inputs data.npz --runs 50 --top 10
python tests/test_profiler.py
```

## Typical report

```
Total latency : 12.40 ms  (50 runs, median 12.31 ms)
Top operators by total duration:
  MatMul      7.82 ms  (63.1%)
  Add         2.10 ms  (16.9%)
  Relu        1.55 ms  (12.5%)
  ...
```

## Files

| Path | Purpose |
|------|---------|
| `SKILL.md` | Agent-facing instructions |
| `scripts/profile.py` | `profile_model()` — warmup, timed runs, op-level aggregation |
| `examples/` | Usage snippets |
| `tests/test_profiler.py` | CPU-only check that profiling runs and yields op stats |
