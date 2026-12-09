"""Registry loading and search for Forge skills.

The registry is the ``registry.json`` file at the repository root. The CLI
locates the repo root by walking up from the current working directory and
then from the installed package location, so ``forge`` works both from a
source checkout (``pip install -e .``) and after a regular install.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class Skill:
    name: str
    description: str
    tags: list[str]
    version: str
    path: str

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Skill":
        return cls(
            name=str(data["name"]),
            description=str(data.get("description", "")),
            tags=list(data.get("tags", [])),
            version=str(data.get("version", "0.0.0")),
            path=str(data.get("path", f"skills/{data['name']}")),
        )


def find_repo_root() -> Path:
    """Return the directory that contains ``registry.json``."""
    candidates: list[Path] = []
    # 1) walk up from cwd
    p = Path.cwd().resolve()
    for _ in range(12):
        candidates.append(p)
        if p == p.parent:
            break
        p = p.parent
    # 2) walk up from this package file
    p = Path(__file__).resolve().parent
    for _ in range(12):
        if p not in candidates:
            candidates.append(p)
        if p == p.parent:
            break
        p = p.parent
    for cand in candidates:
        if (cand / "registry.json").is_file():
            return cand
    raise FileNotFoundError(
        "Could not locate registry.json. Run forge from inside the repository "
        "or install it with 'pip install -e .' from the repo root."
    )


def load_registry() -> list[Skill]:
    root = find_repo_root()
    with open(root / "registry.json", encoding="utf-8") as fh:
        data = json.load(fh)
    return [Skill.from_dict(item) for item in data.get("skills", [])]


def get_skill(name: str) -> Skill | None:
    for skill in load_registry():
        if skill.name == name:
            return skill
    return None


def search(keyword: str) -> list[Skill]:
    kw = keyword.lower()
    results: list[Skill] = []
    for skill in load_registry():
        haystack = " ".join(
            [skill.name, skill.description, " ".join(skill.tags)]
        ).lower()
        if kw in haystack:
            results.append(skill)
    return results
