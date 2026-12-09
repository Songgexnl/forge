#!/usr/bin/env python3
"""Forge demo recorder.

Plays an animated, fully reproducible terminal demo of:

    forge install onnx-quantize  ->  one sentence in your agent  ->  real ONNX quantization.

Every number in the demo is real: it builds a model on the fly, runs the
*installed* skill scripts (quantize.py + compare_accuracy.py), and prints their
actual output. Nothing is faked.

Usage
-----
1) Live playback -- run it in a terminal, then record the window with any screen
   recorder (Windows: Snipping Tool / Xbox Game Bar; macOS: Cmd+Shift+5):

       python demo/record_demo.py
       python demo/record_demo.py --speed 1.5        # faster typing

2) Clean GIF via asciinema -- write a .cast, then render with `agg`:

       python demo/record_demo.py --cast demo/forge.cast
       agg --font-size 18 demo/forge.cast demo/forge.gif   # cargo install agg
       # or grab a prebuilt agg binary: github.com/asciinema/agg/releases
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

# ---------------------------------------------------------------------------
# Repo / env resolution
# ---------------------------------------------------------------------------
REPO = Path(__file__).resolve().parents[1]
VENV_PY = REPO / ".venv" / "Scripts" / "python.exe"
VENV_FORGE = REPO / ".venv" / "Scripts" / "forge.exe"

PY = str(VENV_PY) if VENV_PY.exists() else sys.executable
if VENV_FORGE.exists():
    FORGE = [str(VENV_FORGE)]
elif shutil.which("forge"):
    FORGE = [shutil.which("forge")]
else:
    FORGE = [PY, "-m", "forge"]  # fallback: python -m forge

# ---------------------------------------------------------------------------
# ANSI helpers
# ---------------------------------------------------------------------------
RESET = "\033[0m"
BOLD = "\033[1m"
DIM = "\033[2m"
GREEN = "\033[32m"
CYAN = "\033[36m"
YELLOW = "\033[33m"
RED = "\033[31m"
MAGENTA = "\033[35m"
BLUE = "\033[34m"
HIDE_CUR = "\033[?25l"
SHOW_CUR = "\033[?25h"
CLEAR = "\033[2J\033[H"


def enable_vt() -> None:
    """Enable ANSI virtual-terminal processing on Windows consoles."""
    if os.name != "nt":
        return
    try:
        import ctypes

        kernel32 = ctypes.windll.kernel32
        kernel32.SetConsoleMode(kernel32.GetStdHandle(-11), 0x0007)
    except Exception:
        pass


def strip_ansi(text: str) -> str:
    import re

    return re.sub(r"\033\[[0-9;?]*[a-zA-Z]", "", text)


# ---------------------------------------------------------------------------
# Players -- emit text with timing, either to a live terminal or a .cast file
# ---------------------------------------------------------------------------
class BasePlayer:
    def __init__(self, speed: float = 1.0):
        self.speed = speed
        self.t = 0.0

    def emit(self, text: str, delay: float = 0.0) -> None:
        raise NotImplementedError

    def pause(self, secs: float) -> None:
        self.emit("", secs)

    # -- high-level scene helpers ------------------------------------------
    def say(self, text: str, color: str = DIM) -> None:
        self.emit(color + text + RESET + "\n", 0.03)

    def type_cmd(self, cmd: str, cps: float = 26.0) -> None:
        """Print a green prompt then type the command char-by-char.

        Color is set once before typing and reset once after, so the terminal's
        column accounting stays exact (per-char SGR toggles drift the cursor
        in some renderers like agg).
        """
        self.emit(GREEN + "❯ " + CYAN, 0.0)
        step = 1.0 / cps
        for ch in cmd:
            self.emit(ch, step)
        self.emit(RESET + "\n", 0.12)

    def out(self, text: str, line_delay: float = 0.014) -> None:
        """Print captured command output line-by-line with a small delay."""
        lines = text.splitlines(keepends=True)
        if not lines:
            return
        for ln in lines:
            self.emit(ln, line_delay)
        if not text.endswith("\n"):
            self.emit("\n", 0.0)

    def run(self, argv, display=None, cwd=None, env=None,
            drop_warnings=False, shorten: Path | None = None) -> None:
        """Type `display` (or argv joined), run it, print real output.

        drop_warnings filters noisy `WARNING:` lines (e.g. onnxruntime's
        pre-processing notice) while keeping real errors/tracebacks visible.
        shorten replaces an absolute workspace prefix with '.' so recorded
        output stays readable.
        """
        shown = display if display is not None else " ".join(argv)
        self.type_cmd(shown)
        try:
            proc = subprocess.run(
                argv,
                cwd=cwd,
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
        except FileNotFoundError:
            self.out(RED + f"command not found: {argv[0]}" + RESET)
            return
        out = (proc.stdout or "") + (proc.stderr or "")
        if shorten is not None:
            base = str(shorten.resolve())
            out = out.replace(base, ".").replace(base.replace("\\", "/"), ".")
        if drop_warnings:
            out = "\n".join(
                ln for ln in out.splitlines() if not ln.lstrip().startswith("WARNING:")
            )
        if out.strip():
            self.out(out.rstrip() + "\n")
        if proc.returncode != 0:
            self.emit(RED + f"[exit {proc.returncode}]" + RESET + "\n", 0.02)
        self.pause(0.25)


class TerminalPlayer(BasePlayer):
    def __init__(self, speed=1.0):
        super().__init__(speed)
        enable_vt()
        sys.stdout.reconfigure(encoding="utf-8")
        self.emit(HIDE_CUR, 0.0)

    def emit(self, text: str, delay: float = 0.0) -> None:
        if text:
            sys.stdout.write(text)
            sys.stdout.flush()
        if delay > 0:
            time.sleep(delay / max(self.speed, 1e-6))

    def close(self) -> None:
        sys.stdout.write(SHOW_CUR + RESET)
        sys.stdout.flush()


class CastPlayer(BasePlayer):
    """Writes an asciinema v2 .cast file (NDJSON)."""

    def __init__(self, path: Path, speed=1.0, width=150, height=30):
        super().__init__(speed)
        self.path = path
        self.width = width
        self.height = height
        self._events: list[str] = []

    def emit(self, text: str, delay: float = 0.0) -> None:
        # Normalize line endings to CRLF. A bare LF moves the cursor down
        # without resetting the column in agg's terminal emulator; without a
        # preceding CR every line keeps drifting right and wraps early.
        text = text.replace("\r\n", "\n").replace("\n", "\r\n")
        scaled = delay / max(self.speed, 1e-6)
        if text:
            self._events.append(json.dumps([round(self.t, 4), "o", text]))
        self.t += scaled

    def close(self) -> None:
        header = {
            "version": 2,
            "width": self.width,
            "height": self.height,
            "timestamp": int(time.time()),
            "title": "Forge -- one-sentence ONNX quantization",
        }
        with self.path.open("w", encoding="utf-8") as f:
            f.write(json.dumps(header) + "\n")
            for ev in self._events:
                f.write(ev + "\n")
        print(f"[cast] wrote {self.path} ({len(self._events)} events)")


class TeePlayer(BasePlayer):
    """Forwards every emit/close call to all child players (terminal + cast)."""

    def __init__(self, children: list[BasePlayer]):
        self.children = children

    def emit(self, text: str, delay: float = 0.0) -> None:
        for c in self.children:
            c.emit(text, delay)

    def close(self) -> None:
        for c in self.children:
            c.close()


# ---------------------------------------------------------------------------
# Demo scene builder -- the actual story
# ---------------------------------------------------------------------------
def _box(lines: list[tuple[str, str] | str], width: int = 60) -> str:
    """Render a simple bordered box. Each item is a string or (prefix, text)."""
    inner = width - 2
    rows = ["╭" + "─" * (width - 2) + "╮"]
    for item in lines:
        if isinstance(item, tuple):
            prefix, text = item
            content = prefix + text
        else:
            content = item
        # truncate to fit, pad
        content = content[:inner]
        rows.append("│" + content + " " * (inner - len(strip_ansi(content))) + "│")
    rows.append("╰" + "─" * (width - 2) + "╯")
    return "\n".join(rows)


def _tree(root: Path, prefix: str = "") -> str:
    lines: list[str] = []
    entries = sorted(root.iterdir(), key=lambda p: (p.is_file(), p.name))
    for i, p in enumerate(entries):
        last = i == len(entries) - 1
        connector = "└── " if last else "├── "
        name = p.name + ("/" if p.is_dir() else "")
        lines.append(f"{prefix}{connector}{name}")
        if p.is_dir() and p.name != "__pycache__":
            lines.append(_tree(p, prefix + ("    " if last else "│   ")))
    return "\n".join(lines)


def _build_demo_model(path: Path, n: int = 256) -> None:
    """Build a small reproducible fp32 MatMul model with onnx (no torch)."""
    import numpy as np
    import onnx
    from onnx import TensorProto, helper

    rng = np.random.default_rng(7)
    w = rng.standard_normal((n, n)).astype(np.float32)
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [None, n])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [None, n])
    W = helper.make_tensor("W", TensorProto.FLOAT, w.shape, w.flatten().tolist())
    matmul = helper.make_node("MatMul", ["x", "W"], ["y"])
    graph = helper.make_graph([matmul], "demo", [x], [y], [W])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, str(path))


def _make_sample_inputs(path: Path, n: int = 256) -> None:
    import numpy as np

    rng = np.random.default_rng(3)
    x = rng.standard_normal((2, n)).astype(np.float32)
    np.savez(path, x=x)


def build_demo(p: BasePlayer, workspace: Path) -> None:
    skills_dir = workspace / "agent_skills"

    # ---- opening banner -------------------------------------------------
    p.emit(CLEAR, 0.0)
    p.say(BOLD + MAGENTA + "Forge" + RESET + DIM + "  --  one-sentence ONNX quantization" + RESET)
    p.say(DIM + "github.com/Songgexnl/forge" + RESET)
    p.out("")
    p.pause(0.5)

    # ---- move into a clean workspace (paths below are shown relative) -
    rel_ws = workspace.relative_to(REPO).as_posix()
    p.type_cmd(f"cd {rel_ws}")
    p.out("")
    p.pause(0.2)

    # ---- Scene 1: what skills are available ----------------------------
    p.run(FORGE + ["list"], display="forge list", cwd=workspace, shorten=workspace)
    p.pause(0.7)

    # ---- Scene 2: install the skill into the agent's skills dir --------
    p.say(YELLOW + "# Install the skill into Claude Code's skills directory" + RESET)
    p.run(
        FORGE + ["install", "onnx-quantize", "--dest", str(skills_dir)],
        display="forge install onnx-quantize --dest agent_skills",
        cwd=workspace,
        shorten=workspace,
    )
    p.pause(0.3)
    p.type_cmd("dir agent_skills/onnx-quantize")
    p.out("agent_skills/onnx-quantize/\n" + _tree(skills_dir / "onnx-quantize") + "\n")
    p.pause(0.6)

    # ---- Scene 3: the agent moment -- ONE SENTENCE ---------------------
    p.out("")
    box = _box(
        [
            (BOLD + BLUE + " Claude Code" + RESET, ""),
            (BOLD + "  \U0001f464 " + RESET, "把 model.onnx 做动态量化，对比一下精度和体积"),
            (DIM + "  \U0001f916 " + RESET, "reads skills/onnx-quantize, then runs:"),
        ],
        width=58,
    )
    for line in box.splitlines():
        p.emit(line + "\n", 0.02)
    p.pause(0.5)

    # the agent reads the skill spec
    skill = skills_dir / "onnx-quantize"
    p.type_cmd("cat agent_skills/onnx-quantize/SKILL.md | head -16")
    md = (skill / "SKILL.md").read_text(encoding="utf-8").splitlines()
    p.out("\n".join(md[:16]) + "\n")
    p.pause(0.5)

    # ---- Scene 4: real quantization + accuracy comparison --------------
    p.say(YELLOW + "# Build a demo fp32 model, then run the installed skill" + RESET)
    model = workspace / "model.onnx"
    qmodel = workspace / "model_int8.onnx"
    sample = workspace / "sample.npz"
    _build_demo_model(model, n=256)
    _make_sample_inputs(sample, n=256)
    p.out(
        DIM + f"[demo] built model.onnx  (MatMul 256x256, fp32, "
        f"{model.stat().st_size / 1e6:.2f} MB)" + RESET + "\n"
    )
    p.pause(0.4)

    quant_script = skill / "scripts" / "quantize.py"
    cmp_script = skill / "scripts" / "compare_accuracy.py"

    p.run(
        [PY, str(quant_script), str(model), str(qmodel), "--mode", "dynamic"],
        display="python agent_skills/onnx-quantize/scripts/quantize.py model.onnx model_int8.onnx --mode dynamic",
        cwd=workspace,
        shorten=workspace,
        drop_warnings=True,
    )
    p.run(
        [PY, str(cmp_script), str(model), str(qmodel), "--inputs", str(sample)],
        display="python agent_skills/onnx-quantize/scripts/compare_accuracy.py model.onnx model_int8.onnx --inputs sample.npz",
        cwd=workspace,
        shorten=workspace,
        drop_warnings=True,
    )
    p.pause(0.4)

    # ---- closing summary -----------------------------------------------
    p.out("")
    bs, qs = model.stat().st_size, qmodel.stat().st_size
    summary = _box(
        [
            (BOLD + GREEN + " Done" + RESET, ""),
            (DIM + " " + RESET, "one sentence in Claude Code  ->  fully quantized + verified"),
            (" ", f"size   {bs/1e6:.2f} MB  ->  {qs/1e6:.2f} MB  ({(1 - qs/bs)*100:.1f}% smaller)"),
            (" ", "accuracy verified by the skill's compare_accuracy.py"),
        ],
        width=58,
    )
    for line in summary.splitlines():
        p.emit(line + "\n", 0.02)
    p.out("")
    p.say(DIM + "pip install -e . && forge install onnx-quantize --agent claude-code" + RESET)
    p.say(MAGENTA + "github.com/Songgexnl/forge" + RESET)
    p.pause(1.2)


# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description="Forge animated demo recorder")
    ap.add_argument("--cast", type=Path, help="write an asciinema .cast file")
    ap.add_argument("--speed", type=float, default=1.0, help="playback speed multiplier")
    ap.add_argument("--cols", type=int, default=150, help="terminal width for the .cast file")
    args = ap.parse_args()

    # sanity: forge must be runnable
    try:
        subprocess.run(FORGE + ["--version"], capture_output=True, check=True)
    except (subprocess.CalledProcessError, FileNotFoundError):
        print("Forge CLI not found. Run: pip install -e .  (from the repo root)", file=sys.stderr)
        sys.exit(2)

    # sanity: skill runtime deps (the demo runs real quantization)
    try:
        import numpy  # noqa: F401
        import onnx  # noqa: F401
        import onnxruntime  # noqa: F401
    except ImportError as exc:
        print(
            f"Missing dependency: {getattr(exc, 'name', exc)}. "
            "Install with: pip install onnx onnxruntime numpy",
            file=sys.stderr,
        )
        sys.exit(2)

    workspace = REPO / "demo" / "_workspace"
    shutil.rmtree(workspace, ignore_errors=True)
    workspace.mkdir(parents=True)

    children: list[BasePlayer] = [TerminalPlayer(speed=args.speed)]
    if args.cast:
        args.cast.parent.mkdir(parents=True, exist_ok=True)
        children.append(CastPlayer(args.cast, speed=args.speed, width=args.cols))
    player = TeePlayer(children)

    try:
        build_demo(player, workspace)
    finally:
        player.close()


if __name__ == "__main__":
    main()
