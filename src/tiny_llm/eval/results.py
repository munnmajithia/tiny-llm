import json
import platform
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch


def git_sha() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        return out.stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def environment() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "platform": platform.platform(),
        "device": "cpu",
    }


@dataclass
class RunResult:
    """A committed result file. Fixture scale runs are dev-only by
    bench-methodology.md: they record no timing and publish no numbers."""

    name: str
    seed: int
    dtype: str
    config: dict[str, Any]
    train_config: dict[str, Any]
    baseline_val_loss: float
    final_val_loss: float
    curve: list[dict[str, float]]
    scope: str = "fixture"
    published: bool = False
    git_sha: str = field(default_factory=git_sha)
    env: dict[str, str] = field(default_factory=environment)

    def write(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = asdict(self)
        path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def load_result(path: Path) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(path.read_text())
    return data
