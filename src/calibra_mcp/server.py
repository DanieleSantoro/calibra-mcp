"""calibra-mcp: an MCP server exposing calibration-auditing tools.

Run with:  calibra-mcp            (stdio, for Claude Desktop / Claude Code / any MCP client)
           calibra-mcp --http     (streamable HTTP on :8000/mcp)
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from mcp.server.mcpserver import Image, MCPServer

from . import __version__, data, metrics, plots

mcp = MCPServer(
    name="calibra",
    version=__version__,
    instructions=(
        "Tools to audit the confidence calibration of ML classifiers from saved predictions "
        "(.npz with logits/probs + labels, or .csv). Typical flow: evaluate_calibration -> "
        "reliability_diagram -> fit_temperature (if logits available) -> compare_models."
    ),
)


@mcp.tool()
def evaluate_calibration(path: str, n_bins: int = 15) -> dict[str, Any]:
    """Compute accuracy, ECE, MCE, Brier score and NLL for a predictions file,
    plus a plain-language diagnosis (over/underconfidence)."""
    p = data.load(path)
    report = metrics.evaluate(p.probs, p.labels, n_bins).to_dict()
    report["has_logits"] = p.logits is not None
    return report


@mcp.tool()
def reliability_diagram(paths: list[str], n_bins: int = 15) -> Image:
    """Render a reliability diagram (confidence vs accuracy) for one or more predictions files."""
    series = {}
    for path in paths:
        p = data.load(path)
        series[Path(path).stem] = (p.probs, p.labels)
    return Image(data=plots.reliability_diagram(series, n_bins), format="png")


@mcp.tool()
def fit_temperature(path: str, save_to: str | None = None, n_bins: int = 15) -> dict[str, Any]:
    """Fit temperature scaling on a predictions file that contains logits.
    Returns the optimal temperature and before/after metrics. Optionally saves the
    recalibrated predictions to `save_to` (.npz).

    Note: for a fair estimate, fit on a validation split and evaluate on a test split."""
    p = data.load(path)
    if p.logits is None:
        raise ValueError("temperature scaling needs logits; this file only has probabilities")
    t = metrics.fit_temperature(p.logits, p.labels)
    scaled_logits = p.logits / t
    scaled_probs = metrics.softmax(scaled_logits)
    out = {
        "temperature": t,
        "before": metrics.evaluate(p.probs, p.labels, n_bins).to_dict(),
        "after": metrics.evaluate(scaled_probs, p.labels, n_bins).to_dict(),
    }
    if save_to:
        saved = data.save(
            data.Predictions(p.labels, scaled_probs, scaled_logits, "temperature-scaled"), save_to
        )
        out["saved_to"] = str(saved)
    return out


@mcp.tool()
def compare_models(paths: list[str], n_bins: int = 15) -> dict[str, Any]:
    """Evaluate several predictions files side by side and rank them by ECE."""
    rows = []
    for path in paths:
        p = data.load(path)
        r = metrics.evaluate(p.probs, p.labels, n_bins).to_dict()
        r["path"] = path
        rows.append(r)
    rows.sort(key=lambda r: r["ece"])
    return {"ranking_by_ece": rows, "best": rows[0]["path"] if rows else None}


@mcp.tool()
def generate_demo(
    kind: str = "overconfident", path: str = "demo/overconfident.npz", seed: int = 0
) -> dict[str, Any]:
    """Create a synthetic predictions file to try the tools.
    kind: 'calibrated' | 'overconfident' | 'underconfident'."""
    if kind not in {"calibrated", "overconfident", "underconfident"}:
        raise ValueError("kind must be calibrated, overconfident or underconfident")
    saved = data.save(data.make_demo(kind, seed=seed), path)
    return {"path": str(saved), "kind": kind}


@mcp.prompt()
def audit(path: str) -> str:
    """Full calibration audit of a predictions file."""
    return (
        f"Audit the calibration of the classifier whose predictions are in `{path}`. "
        "1) evaluate_calibration, 2) show a reliability_diagram, 3) if logits are available, "
        "fit_temperature and report the improvement, 4) write a short report: diagnosis, "
        "key numbers, risks for deployment, and a recommendation."
    )


def main() -> None:
    if "--http" in sys.argv:
        mcp.run(transport="streamable-http")
    else:
        mcp.run()


if __name__ == "__main__":
    main()
