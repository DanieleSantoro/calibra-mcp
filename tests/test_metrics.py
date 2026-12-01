import numpy as np
import pytest

from calibra_mcp import data, metrics


def test_perfect_predictions_have_zero_ece():
    labels = np.array([0, 1, 2, 1])
    probs = np.eye(3)[labels]
    assert metrics.ece(probs, labels) == pytest.approx(0.0)
    assert metrics.brier(probs, labels) == pytest.approx(0.0)


def test_calibrated_demo_has_low_ece():
    p = data.make_demo("calibrated", n=20000)
    assert metrics.ece(p.probs, p.labels) < 0.02


@pytest.mark.parametrize("kind,word", [("overconfident", "over"), ("underconfident", "under")])
def test_diagnosis_direction(kind, word):
    p = data.make_demo(kind)
    report = metrics.evaluate(p.probs, p.labels)
    assert report.ece > 0.05
    assert word in report.diagnosis


@pytest.mark.parametrize("kind,expected_t", [("overconfident", 2.5), ("underconfident", 0.4)])
def test_temperature_scaling_recovers_temperature(kind, expected_t):
    p = data.make_demo(kind, n=20000)
    t = metrics.fit_temperature(p.logits, p.labels)
    assert t == pytest.approx(expected_t, rel=0.1)
    fixed = metrics.softmax(p.logits, t)
    assert metrics.ece(fixed, p.labels) < 0.02


def test_rejects_logits_passed_as_probs():
    with pytest.raises(ValueError, match="sum to 1"):
        metrics.ece(np.array([[2.0, 1.0]]), np.array([0]))


def test_roundtrip_npz_and_csv(tmp_path):
    p = data.make_demo("calibrated", n=100, k=3)
    data.save(p, tmp_path / "p.npz")
    loaded = data.load(tmp_path / "p.npz")
    np.testing.assert_allclose(loaded.probs, p.probs)

    csv = tmp_path / "p.csv"
    header = "label," + ",".join(f"p_{i}" for i in range(3))
    np.savetxt(csv, np.column_stack([p.labels, p.probs]), delimiter=",", header=header, comments="")
    loaded = data.load(csv)
    np.testing.assert_allclose(loaded.probs, p.probs)
    assert loaded.logits is None
