"""Loading model predictions and generating demo data.

calibra-mcp is model-agnostic: it audits *predictions*, not models. Export your model's
outputs on a held-out set to a `.npz` with either:

    logits: (N, K) float   # preferred, enables temperature scaling
    probs:  (N, K) float   # rows sum to 1
    labels: (N,)   int

or a `.csv` with columns `label, p_0, p_1, ..., p_{K-1}`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .metrics import softmax


@dataclass
class Predictions:
    labels: np.ndarray
    probs: np.ndarray
    logits: np.ndarray | None = None
    source: str = ""


def load(path: str | Path) -> Predictions:
    p = Path(path).expanduser()
    if not p.exists():
        raise FileNotFoundError(f"no such file: {p}")
    if p.suffix == ".npz":
        d = np.load(p)
        labels = d["labels"].astype(int)
        if "logits" in d:
            logits = d["logits"].astype(float)
            return Predictions(labels, softmax(logits), logits, str(p))
        if "probs" in d:
            return Predictions(labels, d["probs"].astype(float), None, str(p))
        raise ValueError(f"{p} must contain 'logits' or 'probs'")
    if p.suffix == ".csv":
        arr = np.genfromtxt(p, delimiter=",", names=True)
        names = arr.dtype.names or ()
        if "label" not in names:
            raise ValueError("csv needs a 'label' column")
        prob_cols = sorted((n for n in names if n.startswith("p_")), key=lambda s: int(s[2:]))
        probs = np.stack([arr[c] for c in prob_cols], axis=1)
        return Predictions(arr["label"].astype(int), probs, None, str(p))
    raise ValueError(f"unsupported file type: {p.suffix} (use .npz or .csv)")


def make_demo(
    kind: str = "overconfident", n: int = 5000, k: int = 10, seed: int = 0
) -> Predictions:
    """Synthetic classifier outputs with a known calibration behaviour.

    kind: 'calibrated' | 'overconfident' | 'underconfident'
    """
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, k, size=n)
    # "true" calibrated logits: signal on the correct class + noise
    logits = rng.normal(0, 1.0, size=(n, k))
    logits[np.arange(n), labels] += 2.0
    # Sample labels from the model itself -> perfectly calibrated by construction
    true_probs = softmax(logits)
    labels = np.array([rng.choice(k, p=row) for row in true_probs])
    temperature = {"calibrated": 1.0, "overconfident": 0.4, "underconfident": 2.5}[kind]
    shown = logits / temperature
    return Predictions(labels, softmax(shown), shown, f"demo:{kind}")


def save(preds: Predictions, path: str | Path) -> Path:
    p = Path(path).expanduser()
    p.parent.mkdir(parents=True, exist_ok=True)
    arrays = {"labels": preds.labels}
    if preds.logits is not None:
        arrays["logits"] = preds.logits
    else:
        arrays["probs"] = preds.probs
    np.savez_compressed(p, **arrays)
    return p
