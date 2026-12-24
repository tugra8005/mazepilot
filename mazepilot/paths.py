"""Where things live in the repository."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
RUNS = ROOT / "runs"
DEFAULT_CKPT = ROOT / "checkpoints" / "brain-8m"
DEFAULT_WORLD = ROOT / "worlds" / "generated" / "maze.sdf"
