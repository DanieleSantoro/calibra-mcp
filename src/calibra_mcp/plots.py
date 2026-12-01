"""Reliability diagrams rendered to PNG bytes."""

from __future__ import annotations

import io

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .metrics import ece, reliability_bins  # noqa: E402


def reliability_diagram(
    series: dict[str, tuple[np.ndarray, np.ndarray]], n_bins: int = 15
) -> bytes:
    """Plot one or more {name: (probs, labels)} on the same reliability diagram."""
    fig, ax = plt.subplots(figsize=(5.5, 5.5), dpi=120)
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", linewidth=1, label="perfect")
    for name, (probs, labels) in series.items():
        bins = [b for b in reliability_bins(probs, labels, n_bins) if b.count > 0]
        conf = [b.confidence for b in bins]
        acc = [b.accuracy for b in bins]
        e = ece(probs, labels, n_bins)
        ax.plot(conf, acc, marker="o", linewidth=1.8, label=f"{name} (ECE {e:.3f})")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Confidence")
    ax.set_ylabel("Accuracy")
    ax.set_title("Reliability diagram")
    ax.legend(loc="upper left", frameon=False)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    return buf.getvalue()
