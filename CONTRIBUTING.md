# Contributing to Forge

Thanks for your interest in making Forge better! This project grows by adding
high-quality, verified AI-engineering skills for coding agents.

## What to contribute

- **New skills** — see [`docs/SKILL_SPEC.md`](docs/SKILL_SPEC.md) for the
  contract. Every skill needs a `SKILL.md`, `README.md`, `scripts/`,
  `examples/`, and a `tests/` script that passes on CPU.
- **Better existing skills** — more accurate steps, real model examples,
  sharper troubleshooting notes.
- **Agent support** — help us detect the skills directory for more coding
  agents (see `forge/agents.py`).
- **Docs, typo fixes, demo recordings** — all welcome.

## Getting started

1. Fork & clone the repo.
2. Create an isolated environment and install the CLI in editable mode:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate          # Windows
   pip install -e .
   ```
3. Verify everything works:
   ```bash
   forge --version
   forge list
   python skills/onnx-export-verify/tests/test_export_verify.py
   ```

## Adding a skill

1. Create `skills/<your-skill>/` following `docs/SKILL_SPEC.md`.
2. Add an entry to `registry.json`.
3. Make sure `python skills/<your-skill>/tests/test_*.py` prints `PASS`.
4. Open a PR describing what the skill does and why it's useful.

## Code style

- Python: type hints + docstrings; keep dependencies minimal (CLI is stdlib-only).
- Run the relevant `tests/` script before submitting.
- Keep examples runnable on CPU.

## Reporting issues

Use the issue templates. For bugs, include your OS, Python version, the
command you ran, and the full output.
