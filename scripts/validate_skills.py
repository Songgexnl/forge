"""Validate all Forge skills: structure + SKILL.md frontmatter.

Run from the repo root:

    python scripts/validate_skills.py

Exits 0 if every skill in registry.json has the required layout and a valid
frontmatter (name + description). Used by contributors and CI.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REQUIRED_FILES = ["SKILL.md", "README.md"]
REQUIRED_DIRS = ["scripts", "examples", "tests"]
REQUIRED_FM = ["name", "description"]


def parse_frontmatter(text: str) -> dict[str, str] | None:
    if not text.startswith("---"):
        return None
    parts = text.split("---", 2)
    if len(parts) < 3:
        return None
    fm: dict[str, str] = {}
    for line in parts[1].splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if ":" in line:
            k, _, v = line.partition(":")
            fm[k.strip()] = v.strip().strip('"').strip("'")
    return fm


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    with open(root / "registry.json", encoding="utf-8") as fh:
        registry = json.load(fh)
    skills = registry.get("skills", [])

    errors: list[str] = []
    for entry in skills:
        name = entry["name"]
        sdir = root / entry["path"]
        if not sdir.is_dir():
            errors.append(f"{name}: directory missing ({sdir})")
            continue
        for f in REQUIRED_FILES:
            if not (sdir / f).is_file():
                errors.append(f"{name}: missing {f}")
        for d in REQUIRED_DIRS:
            if not (sdir / d).is_dir():
                errors.append(f"{name}: missing {d}/")
        skill_md = sdir / "SKILL.md"
        if skill_md.is_file():
            fm = parse_frontmatter(skill_md.read_text(encoding="utf-8"))
            if fm is None:
                errors.append(f"{name}: SKILL.md has no valid frontmatter")
            else:
                for key in REQUIRED_FM:
                    if not fm.get(key):
                        errors.append(f"{name}: SKILL.md missing '{key}'")

    if errors:
        print("SKILL VALIDATION FAILED:")
        for e in errors:
            print("  -", e)
        return 1
    print(f"OK: validated {len(skills)} skills")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
