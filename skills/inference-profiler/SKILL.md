---
name: inference-profiler
description: Profile ONNX Runtime inference to find operator-level bottlenecks and tune threads / IO binding.
triggers:
  - profile inference
  - onnxruntime performance
  - slow inference
  - latency bottleneck
  - optimize onnxruntime
  - intra op threads
dependencies:
  - onnxruntime
  - numpy
version: 0.1.0
---

# inference-profiler

## When to use

Use this skill when ONNX Runtime inference is too slow and you need to find
**where** the time goes — which operators dominate, whether thread settings
are wrong, or whether graph optimizations are disabled. Profiling turns "it's
slow" into "Node X (Conv) takes 62% of latency; try fusing or quantizing it."

## Procedure

1. **Enable profiling** on the session:
   `SessionOptions.enable_profiling = True` (set a `profile_file_prefix`).
2. **Warm up** (5-10 runs) so one-time setup (constant folding, memory
   allocation) doesn't pollute measurements.
3. **Run N iterations** (>= 20) and time the wall clock → average latency.
4. **End profiling** with `session.end_profiling()` → returns a JSON file.
5. **Aggregate** the profile by `op_name` (sum `dur` per operator type) and
   print the Top N operators by total time.
6. **Tune**:
   - Set `intra_op_num_threads` / `inter_op_num_threads` (start = physical
     cores; over-subscription hurts).
   - Set `execution_mode = ORT_PARALLEL` for graphs with parallel branches.
   - Enable `graph_optimization_level = ORT_ENABLE_ALL`.
   - Use IO binding to avoid host↔device copies (GPU).
   - Quantize the hot ops (see `onnx-quantize`).
7. **Re-profile** after each change and compare — only keep changes that the
   profile proves help.

## Example

```bash
python scripts/profile.py model.onnx --inputs data.npz --runs 50 --top 10
```

In code:

```python
from scripts.profile import profile_model
stats = profile_model("model.onnx", {"input": x_np}, n_runs=50)
stats.print_report(top_n=10)
```

## Reading the report

- **Total latency** — wall-clock per inference (ms).
- **Top ops** — operator types ranked by cumulative duration. A single op
  >40% is a clear optimization target.
- **Thread setting** — compare latency across `intra_op_num_threads` ∈
  {1, 2, 4, 8, physical_cores}; pick the fastest (often NOT the max).

## Common pitfalls

- **Profiling without warmup** — the first run includes graph compilation
  and allocation; it dominates and misleads. Always warm up.
- **`enable_profiling` on every request in production** — profiling adds
  overhead; only enable it in dev/benchmark.
- **Too few runs** — N < 10 gives noisy numbers; use >= 20, report median.
- **Changing many knobs at once** — change one setting, re-profile, compare.
  Otherwise you can't tell what helped.
- **Ignoring graph optimizations** — `ORT_DISABLE_ALL` is for correctness
  checks, not performance; always profile with `ORT_ENABLE_ALL`.
- **CPU-only model on GPU EP** — if the model has unsupported ops it silently
  falls back to CPU; check the providers list.

## Verification

```bash
pip install onnxruntime numpy onnx
python tests/test_profiler.py   # prints PASS on success
```
