# Forge Skill Specification

This document defines the contract every Forge skill must follow so that:

1. The `forge` CLI can discover, install and index it.
2. Coding agents (Claude Code, Cursor, Trae, ...) can read and execute it.
3. Third-party contributors can add new skills without touching CLI code.

## 1. Directory layout

Every skill lives under `skills/<skill-name>/` and is self-contained:

```
skills/<skill-name>/
├── SKILL.md          # Agent instruction file (frontmatter + body). REQUIRED.
├── README.md         # Human-facing usage docs for the skill. REQUIRED.
├── scripts/          # Runnable helper scripts the agent can invoke.
├── examples/         # Minimal runnable examples (input data + commands).
└── tests/            # Verification scripts proving the skill works on CPU.
```

`SKILL.md` and `README.md` are required; `scripts/`, `examples/`, `tests/`
should exist as directories (they may be empty only for pure-doc skills, but
every Forge skill ships a `tests/` check).

## 2. `SKILL.md` frontmatter

`SKILL.md` must start with a YAML frontmatter block delimited by `---`:

```yaml
---
name: onnx-export-verify
description: Export a PyTorch model to ONNX and verify numerical correctness.
triggers:
  - export onnx
  - verify onnx output
  - pytorch to onnx
dependencies:
  - onnx
  - onnxruntime
  - torch  # only if the skill's examples/scripts need it
version: 0.1.0
---
```

Fields:

| Field          | Required | Description                                                       |
|----------------|----------|-------------------------------------------------------------------|
| `name`         | yes      | Must equal the directory name and the registry `name`.            |
| `description`  | yes      | One-line summary, also mirrored in `registry.json`.              |
| `triggers`     | yes      | Phrases that should activate the skill (helps agents & search).   |
| `dependencies` | yes      | Python packages the skill's scripts/examples may need. May be `[]`. |
| `version`      | yes      | Semver of the skill, mirrored in `registry.json`.                |

## 3. `SKILL.md` body

The body (after frontmatter) is what the coding agent reads. It MUST contain:

- **When to use** — the concrete situation that triggers the skill.
- **Step-by-step procedure** — numbered, copy-pasteable commands.
- **Example** — at least one real runnable example (point to `examples/`).
- **Common pitfalls / troubleshooting** — the expert knowledge that makes this skill worth using.
- **Verification** — how to confirm success (point to `tests/`).

## 4. `registry.json` entry

Register the skill in `/registry.json`:

```json
{
  "name": "onnx-export-verify",
  "description": "...",
  "tags": ["onnx", "export"],
  "version": "0.1.0",
  "path": "skills/onnx-export-verify"
}
```

The CLI reads this file for `list` / `search` / `install`. No CLI code change
is needed to add a skill — only a new directory + a registry entry.

## 5. Verification requirement

Each skill's `tests/` must contain a script (e.g. `test_<name>.py`) that:

- Runs on **CPU only** (no GPU required).
- Uses small models or **synthetic data** so it is fast and offline-capable
  (a one-time small download to a cache dir is allowed).
- Exits with code `0` and prints `PASS` on success, non-zero on failure.

This script is the evidence that the skill's core flow actually works.

## 6. Naming

- Skill names: lowercase, hyphen-separated, descriptive (`onnx-quantize`).
- Avoid names already used in `registry.json`.
