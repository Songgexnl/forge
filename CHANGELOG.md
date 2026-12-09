# Changelog

All notable changes to Forge are documented here.

## [0.1.0] - 2026-12-09

### Added
- `forge` CLI: `install`, `list`, `search`, `remove`, `update` with
  `--agent` (claude-code / cursor / trae) and `--dest` override.
- 6 verified AI-engineering skills:
  - `onnx-export-verify` — PyTorch → ONNX export + numeric correctness check
  - `onnx-quantize` — dynamic/static quantization + accuracy/size comparison
  - `tts-pipeline` — text → acoustic → vocoder pipeline (ONNX Runtime)
  - `asr-pipeline` — audio → features → encoder → CTC decode pipeline
  - `local-model-deploy` — generate a FastAPI + ONNX Runtime service + Dockerfile
  - `inference-profiler` — operator-level latency profiling & thread tuning
- `registry.json` skill index powering `list` / `search`.
- Skill specification in `docs/SKILL_SPEC.md` for contributors.
- CPU-only test suite for every skill (synthetic data, no model download).
