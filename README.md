<div align="center">

# Forge

**给 AI 编码 Agent 装上「AI 工程化」能力的开源技能包**

Verified, installable AI-engineering skills for coding agents — so Claude Code,
Cursor and Trae actually know how to export ONNX, quantize models, build
TTS/ASR pipelines, deploy models and profile inference.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.9%2B-blue)](https://www.python.org/)
[![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-1.16%2B-green)](https://onnxruntime.ai/)
[![CPU-ready](https://img.shields.io/badge/runs%20on-CPU-orange)]()

</div>

<p align="center">
  <img src="demo/forge.gif" alt="Forge demo — install a skill, give a one-sentence prompt, get a verified ONNX quantization (cosine 0.99996, 74% smaller)" width="900">
</p>

---

## Why Forge

Coding agents (Claude Code, Cursor, Trae, …) write decent *code*, but they
don't know *AI engineering*:

- They export a PyTorch model to ONNX but never **verify the outputs match**.
- They quantize a model and ship it without **checking accuracy or size**.
- They wire a TTS model but mismatch the **mel-spectrogram parameters** → garbage audio.
- They wrap a model in an API but **reload it on every request** → 100× slower.

The tutorials for this are scattered, outdated, and impossible to verify.
Forge fixes that: a set of **verified, copy-pasteable Agent skills** plus a
one-line installer, so your agent gets expert AI-engineering behavior in
seconds — and every skill ships a CPU-runnable test proving it works.

## Skills

| Skill | What your agent learns |
|-------|------------------------|
| [`onnx-export-verify`](skills/onnx-export-verify) | PyTorch → ONNX export + numeric correctness check |
| [`onnx-quantize`](skills/onnx-quantize) | Dynamic/static quantization + accuracy & size comparison |
| [`tts-pipeline`](skills/tts-pipeline) | Text → acoustic model → vocoder pipeline (ONNX Runtime) |
| [`asr-pipeline`](skills/asr-pipeline) | Audio → features → encoder → CTC decode pipeline |
| [`local-model-deploy`](skills/local-model-deploy) | Generate a FastAPI + ONNX Runtime service + Dockerfile |
| [`inference-profiler`](skills/inference-profiler) | Operator-level latency profiling & thread tuning |

Browse all: `forge list` / `forge search <keyword>`.

## Quick start

```bash
# 1. Install the CLI (zero third-party deps for the CLI itself)
git clone https://github.com/Songgexnl/forge.git
cd forge
pip install -e .

# 2. See what's available
forge list

# 3. Install a skill into your agent
forge install onnx-export-verify --agent claude-code
#    (also supports --agent cursor / trae, or --dest /custom/path)

# 4. Your agent can now read and follow the skill. Done.
```

Install everything at once:

```bash
forge install --all --agent claude-code
```

## How it works

A Forge skill is a self-contained directory:

```
skills/<name>/
├── SKILL.md      # the instructions your agent reads (frontmatter + steps)
├── README.md     # human-facing docs
├── scripts/      # runnable helpers the agent invokes
├── examples/     # minimal runnable examples
└── tests/        # a CPU-only script proving the skill works
```

`forge install` copies a skill into your agent's skills directory
(`~/.claude/skills`, `~/.cursor/skills`, `~/.trae/skills`), where the agent
picks it up automatically. See [`docs/SKILL_SPEC.md`](docs/SKILL_SPEC.md) for
the full contract.

## Verify a skill

Every skill ships a test that runs on CPU with synthetic data (no model
download):

```bash
pip install onnx onnxruntime numpy
python skills/onnx-export-verify/tests/test_export_verify.py   # prints PASS
```

## Supported agents

| Agent | Default skills dir | Env override |
|-------|--------------------|--------------|
| Claude Code | `~/.claude/skills` | `FORGE_CLAUDE_CODE_SKILLS_DIR` |
| Cursor | `~/.cursor/skills` | `FORGE_CURSOR_SKILLS_DIR` |
| Trae | `~/.trae/skills` | `FORGE_TRAE_SKILLS_DIR` |

Any path can be overridden with `--dest`.

## CLI reference

```bash
forge list [--installed]            # list available / installed skills
forge search <keyword>              # search the registry
forge install <skill>... [--all] --agent <name> [--dest PATH] [--dry-run]
forge remove <skill>... --agent <name> [--dest PATH]
forge update [<skill>...] [--all]   # reinstall from the repo
```

## Roadmap

- [ ] Skills: LoRA adapter serving, embedding/RAG pipeline, GPU kernel tuning
- [ ] `forge test --all` to run every skill's verification in one command
- [ ] A hosted skill registry for one-line `pip install`-like discovery
- [ ] More agent integrations (Copilot, Windsurf, Cline)

## Contributing

New skills, better examples, and agent-support PRs are very welcome. See
[`CONTRIBUTING.md`](CONTRIBUTING.md) and [`docs/SKILL_SPEC.md`](docs/SKILL_SPEC.md).

## License

MIT © Forge Contributors
