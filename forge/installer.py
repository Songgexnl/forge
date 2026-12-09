"""Install / remove / list skills into an agent's skills directory."""

from __future__ import annotations

import shutil
from pathlib import Path

from forge import registry
from forge.registry import Skill

MARKER = ".forge_installed"  # file written into each installed skill dir


def skill_source(skill: Skill) -> Path:
    return registry.find_repo_root() / skill.path


def is_installed(dest: Path, name: str) -> bool:
    return (dest / name / "SKILL.md").is_file()


def installed_skills(dest: Path) -> list[str]:
    if not dest.is_dir():
        return []
    return sorted(
        p.name for p in dest.iterdir() if (p / "SKILL.md").is_file()
    )


def install_skill(skill: Skill, dest: Path, dry_run: bool = False) -> bool:
    """Copy one skill into ``dest``. Returns True if installed/updated."""
    src = skill_source(skill)
    if not src.is_dir():
        raise FileNotFoundError(f"Skill source not found: {src}")
    target = dest / skill.name
    action = "update" if target.exists() else "install"
    if dry_run:
        print(f"[dry-run] would {action} {skill.name} -> {target}")
        return True
    if target.exists():
        shutil.rmtree(target)
    shutil.copytree(src, target)
    (target / MARKER).write_text(skill.version + "\n", encoding="utf-8")
    print(f"[forge] {action}ed {skill.name} -> {target}")
    return True


def remove_skill(name: str, dest: Path, dry_run: bool = False) -> bool:
    target = dest / name
    if not target.is_dir():
        print(f"[forge] not installed: {name} (looked in {dest})")
        return False
    if dry_run:
        print(f"[dry-run] would remove {target}")
        return True
    shutil.rmtree(target)
    print(f"[forge] removed {name}")
    return True
