"""Forge command-line interface.

Usage:
    forge list [--installed] [--agent NAME | --dest PATH]
    forge search <keyword>
    forge install <skill>... [--all] [--agent NAME] [--dest PATH] [--dry-run]
    forge remove <skill>... [--agent NAME | --dest PATH] [--dry-run]
    forge update [<skill>...] [--all] [--agent NAME] [--dest PATH]
"""

from __future__ import annotations

import argparse
import sys

from forge import __version__, agents, installer, registry


def _add_agent_dest(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--agent",
        default="claude-code",
        choices=agents.supported_agents(),
        help="target coding agent (default: claude-code)",
    )
    p.add_argument(
        "--dest",
        default=None,
        help="override the target skills directory (wins over --agent)",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="forge",
        description=(
            "Forge - install verified AI-engineering skills into your coding "
            "agent (Claude Code, Cursor, Trae, ...)."
        ),
    )
    parser.add_argument(
        "--version", action="version", version=f"forge {__version__}"
    )
    sub = parser.add_subparsers(dest="command", metavar="<command>")

    p_list = sub.add_parser("list", help="list available or installed skills")
    p_list.add_argument(
        "--installed", action="store_true", help="list installed skills instead"
    )
    _add_agent_dest(p_list)

    p_search = sub.add_parser("search", help="search the skill registry")
    p_search.add_argument("keyword", help="keyword to match name/description/tags")

    p_install = sub.add_parser("install", help="install one or more skills")
    p_install.add_argument("skills", nargs="*", help="skill name(s) to install")
    p_install.add_argument(
        "--all", action="store_true", help="install every skill in the registry"
    )
    _add_agent_dest(p_install)
    p_install.add_argument(
        "--dry-run", action="store_true", help="print actions without copying"
    )

    p_remove = sub.add_parser("remove", help="remove installed skills")
    p_remove.add_argument("skills", nargs="+", help="skill name(s) to remove")
    _add_agent_dest(p_remove)
    p_remove.add_argument(
        "--dry-run", action="store_true", help="print actions without deleting"
    )

    p_update = sub.add_parser("update", help="reinstall skills from the repo")
    p_update.add_argument("skills", nargs="*", help="skill name(s) to update")
    p_update.add_argument(
        "--all", action="store_true", help="update all installed skills"
    )
    _add_agent_dest(p_update)

    return parser


def _print_table(rows: list[tuple[str, str]]) -> None:
    if not rows:
        print("(none)")
        return
    width = max(len(r[0]) for r in rows)
    for name, desc in rows:
        print(f"  {name.ljust(width)}  {desc}")


def cmd_list(args: argparse.Namespace) -> int:
    try:
        if args.installed:
            dest = agents.resolve_dest(args.agent, args.dest)
            names = installer.installed_skills(dest)
            print(f"Installed skills in {dest}:")
            _print_table([(n, "") for n in names])
        else:
            skills = registry.load_registry()
            print("Available skills:")
            _print_table([(s.name, s.description) for s in skills])
    except (ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


def cmd_search(args: argparse.Namespace) -> int:
    try:
        results = registry.search(args.keyword)
        print(f"Skills matching '{args.keyword}':")
        _print_table([(s.name, s.description) for s in results])
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


def _select_skills(args: argparse.Namespace) -> list[registry.Skill]:
    if args.all:
        return registry.load_registry()
    selected: list[registry.Skill] = []
    for name in args.skills:
        skill = registry.get_skill(name)
        if skill is None:
            raise ValueError(f"unknown skill '{name}' (try 'forge list')")
        selected.append(skill)
    return selected


def cmd_install(args: argparse.Namespace) -> int:
    if not args.all and not args.skills:
        print("error: specify a skill name or --all", file=sys.stderr)
        return 1
    try:
        skills = _select_skills(args)
        dest = agents.resolve_dest(args.agent, args.dest)
        for skill in skills:
            installer.install_skill(skill, dest, dry_run=args.dry_run)
    except (ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


def cmd_remove(args: argparse.Namespace) -> int:
    try:
        dest = agents.resolve_dest(args.agent, args.dest)
        for name in args.skills:
            installer.remove_skill(name, dest, dry_run=args.dry_run)
    except (ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


def cmd_update(args: argparse.Namespace) -> int:
    try:
        dest = agents.resolve_dest(args.agent, args.dest)
        if args.all or not args.skills:
            names = installer.installed_skills(dest)
            if not names:
                print(f"nothing installed in {dest}")
                return 0
        else:
            names = args.skills
        for name in names:
            skill = registry.get_skill(name)
            if skill is None:
                print(f"[forge] skip unknown skill '{name}'", file=sys.stderr)
                continue
            installer.install_skill(skill, dest, dry_run=False)
    except (ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


HANDLERS = {
    "list": cmd_list,
    "search": cmd_search,
    "install": cmd_install,
    "remove": cmd_remove,
    "update": cmd_update,
}


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    handler = HANDLERS.get(args.command)
    if handler is None:  # pragma: no cover - argparse guards this
        parser.print_help()
        return 1
    return handler(args)


if __name__ == "__main__":
    raise SystemExit(main())
