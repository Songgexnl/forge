"""Resolve the skills directory for each supported coding agent.

Default paths are best-effort. Any agent can be overridden with an environment
variable ``FORGE_<AGENT>_SKILLS_DIR`` (agent name uppercased, hyphens ->
underscores) or with the CLI ``--dest`` flag, which always wins.
"""

from __future__ import annotations

import os
from pathlib import Path

# agent key -> default skills directory relative to the user home
DEFAULT_DIRS: dict[str, str] = {
    "claude-code": os.path.join(".claude", "skills"),
    "cursor": os.path.join(".cursor", "skills"),
    "trae": os.path.join(".trae", "skills"),
}


def supported_agents() -> list[str]:
    return sorted(DEFAULT_DIRS.keys())


def _env_override(agent: str) -> str | None:
    key = "FORGE_" + agent.upper().replace("-", "_") + "_SKILLS_DIR"
    return os.environ.get(key)


def resolve_dest(agent: str, dest: str | None = None) -> Path:
    """Return the target skills directory for ``agent``.

    Precedence: explicit ``--dest`` > env var > default home path.
    Raises ValueError for unknown agents.
    """
    if dest:
        return Path(dest).expanduser().resolve()
    if agent not in DEFAULT_DIRS:
        raise ValueError(
            f"Unknown agent '{agent}'. Supported agents: "
            + ", ".join(supported_agents())
            + ". Use --dest <path> to install to a custom directory."
        )
    override = _env_override(agent)
    if override:
        return Path(override).expanduser().resolve()
    return (Path.home() / DEFAULT_DIRS[agent]).resolve()
