"""Regenerate the README results section from committed result files.

Nothing in the results section is hand-typed; this is the only writer.
"""

from pathlib import Path
from typing import Any

from tiny_llm.eval.loss import perplexity
from tiny_llm.eval.results import load_result

ROOT = Path(__file__).resolve().parents[3]
RESULTS_DIR = ROOT / "results"
README = ROOT / "README.md"
START = "<!-- BEGIN GENERATED RESULTS -->"
END = "<!-- END GENERATED RESULTS -->"


def render_run(result: dict[str, Any]) -> list[str]:
    cfg = result["config"]
    lines = [
        f"### `{result['name']}` — fixture scale, CPU, dev-only",
        "",
        f"{cfg['n_params']:,} parameters "
        f"({cfg['n_layers']} layers, d_model {cfg['d_model']}, "
        f"{cfg['n_heads']} heads, vocab {cfg['vocab_size']}), "
        f"seed {result['seed']}, {result['dtype']}.",
        "",
        "| Step | Train loss | Val loss | Val perplexity |",
        "|---:|---:|---:|---:|",
        f"| 0 (untrained) | — | {result['baseline_val_loss']:.3f} "
        f"| {perplexity(result['baseline_val_loss']):.1f} |",
    ]
    for point in result["curve"]:
        lines.append(
            f"| {int(point['step'])} | {point['train_loss']:.3f} "
            f"| {point['val_loss']:.3f} | {perplexity(point['val_loss']):.1f} |"
        )
    lines += [
        "",
        f"Val loss falls from {result['baseline_val_loss']:.3f} "
        f"(untrained baseline) to {result['final_val_loss']:.3f}.",
        "",
        "Loss values only: no timing or throughput number is measured here.",
        "Performance numbers come from a designated benchmark environment,",
        "which the fixture run is not.",
    ]
    return lines


def build_section() -> str:
    paths = sorted(RESULTS_DIR.glob("*.json"))
    if not paths:
        return "_No committed result files._"
    blocks = [render_run(load_result(path)) for path in paths]
    return "\n".join("\n".join(block) for block in blocks)


def main() -> None:
    text = README.read_text()
    if START not in text or END not in text:
        raise SystemExit("README is missing the generated results markers")
    head, rest = text.split(START, 1)
    _, tail = rest.split(END, 1)
    README.write_text(f"{head}{START}\n\n{build_section()}\n\n{END}{tail}")
    print(f"regenerated results section in {README}")


if __name__ == "__main__":
    main()
