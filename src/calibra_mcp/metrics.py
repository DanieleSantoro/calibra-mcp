"""Calibration metrics for multiclass classifiers.

All functions take `probs` of shape (N, K) (rows sum to 1) and integer `labels` of shape (N,).
Binary classifiers are handled by passing two columns [1 - p, p].
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

EPS = 1e-12


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = logits / temperature
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def _validate(probs: np.ndarray, labels: np.ndarray) -> None:
    if probs.ndim != 2:
        raise ValueError(f"probs must be 2D (N, K), got shape {probs.shape}")
    if labels.shape != (probs.shape[0],):
        raise ValueError(f"labels must have shape ({probs.shape[0]},), got {labels.shape}")
    if not np.allclose(probs.sum(axis=1), 1.0, atol=1e-3):
        raise ValueError("rows of probs must sum to 1 (did you pass logits? use logits=...)")


@dataclass
class Bin:
    lower: float
    upper: float
    count: int
    confidence: float
    accuracy: float


def reliability_bins(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> list[Bin]:
    """Equal-width bins over top-label confidence."""
    _validate(probs, labels)
    conf = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == labels).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    # right-closed bins, first bin includes 0
    idx = np.clip(np.searchsorted(edges, conf, side="left") - 1, 0, n_bins - 1)
    bins = []
    for b in range(n_bins):
        mask = idx == b
        n = int(mask.sum())
        bins.append(
            Bin(
                lower=float(edges[b]),
                upper=float(edges[b + 1]),
                count=n,
                confidence=float(conf[mask].mean()) if n else 0.0,
                accuracy=float(correct[mask].mean()) if n else 0.0,
            )
        )
    return bins


def ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    """Expected Calibration Error (top-label, equal-width bins)."""
    bins = reliability_bins(probs, labels, n_bins)
    n = probs.shape[0]
    return float(sum(b.count / n * abs(b.accuracy - b.confidence) for b in bins))


def mce(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    """Maximum Calibration Error over non-empty bins."""
    bins = reliability_bins(probs, labels, n_bins)
    gaps = [abs(b.accuracy - b.confidence) for b in bins if b.count > 0]
    return float(max(gaps)) if gaps else 0.0


def brier(probs: np.ndarray, labels: np.ndarray) -> float:
    """Multiclass Brier score (mean squared error vs one-hot)."""
    _validate(probs, labels)
    onehot = np.eye(probs.shape[1])[labels]
    return float(((probs - onehot) ** 2).sum(axis=1).mean())


def nll(probs: np.ndarray, labels: np.ndarray) -> float:
    """Negative log-likelihood."""
    _validate(probs, labels)
    return float(-np.log(probs[np.arange(len(labels)), labels] + EPS).mean())


@dataclass
class CalibrationReport:
    n_samples: int
    n_classes: int
    accuracy: float
    mean_confidence: float
    ece: float
    mce: float
    brier: float
    nll: float
    diagnosis: str

    def to_dict(self) -> dict:
        return asdict(self)


def diagnose(accuracy: float, mean_conf: float, ece_value: float) -> str:
    gap = mean_conf - accuracy
    if ece_value < 0.02:
        level = "well calibrated"
    elif ece_value < 0.05:
        level = "slightly miscalibrated"
    elif ece_value < 0.10:
        level = "moderately miscalibrated"
    else:
        level = "severely miscalibrated"
    if abs(gap) < 0.01:
        direction = "no systematic bias"
    elif gap > 0:
        direction = f"overconfident by {gap:.1%} on average"
    else:
        direction = f"underconfident by {-gap:.1%} on average"
    return f"{level} ({direction})"


def evaluate(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> CalibrationReport:
    _validate(probs, labels)
    acc = float((probs.argmax(axis=1) == labels).mean())
    conf = float(probs.max(axis=1).mean())
    e = ece(probs, labels, n_bins)
    return CalibrationReport(
        n_samples=int(probs.shape[0]),
        n_classes=int(probs.shape[1]),
        accuracy=acc,
        mean_confidence=conf,
        ece=e,
        mce=mce(probs, labels, n_bins),
        brier=brier(probs, labels),
        nll=nll(probs, labels),
        diagnosis=diagnose(acc, conf, e),
    )


def fit_temperature(
    logits: np.ndarray, labels: np.ndarray, t_min: float = 0.05, t_max: float = 20.0
) -> float:
    """Temperature scaling (Guo et al., 2017): find T minimising NLL.

    Uses golden-section search on log(T); NLL is unimodal in T.
    """

    def loss(log_t: float) -> float:
        return nll(softmax(logits, float(np.exp(log_t))), labels)

    a, b = np.log(t_min), np.log(t_max)
    phi = (np.sqrt(5) - 1) / 2
    c, d = b - phi * (b - a), a + phi * (b - a)
    fc, fd = loss(c), loss(d)
    for _ in range(80):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - phi * (b - a)
            fc = loss(c)
        else:
            a, c, fc = c, d, fd
            d = a + phi * (b - a)
            fd = loss(d)
    return float(np.exp((a + b) / 2))
