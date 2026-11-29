import numpy as np
import pytest

from my_jev.metrics import (
    CalibrationMetrics,
    expected_calibration_error,
    multiclass_metrics,
)


def test_perfect_predictions_have_perfect_metrics():
    metrics = multiclass_metrics(
        [
            np.array([1.0, 0.0]),
            np.array([0.0, 1.0]),
        ],
        [0, 1],
    )
    assert metrics.accuracy == 1.0
    assert metrics.brier < 1e-12
    assert metrics.nll < 1e-8
    assert metrics.ece < 1e-12


def test_ece_detects_overconfidence():
    confidence = np.array(
        [0.9, 0.9, 0.9, 0.9]
    )
    correct = np.array(
        [1.0, 0.0, 0.0, 0.0]
    )
    assert (
        expected_calibration_error(
            confidence,
            correct,
        )
        > 0.5
    )


def test_soft_targets_are_scored_as_distributions():
    metrics = multiclass_metrics(
        [np.array([0.8, 0.2])],
        [np.array([0.75, 0.25])],
    )
    assert metrics.accuracy == pytest.approx(
        0.75
    )
    assert metrics.brier == pytest.approx(
        0.005
    )
    assert metrics.ece == pytest.approx(
        0.05
    )


def test_empty_inputs_return_zero_metrics():
    assert multiclass_metrics([], []) == CalibrationMetrics(
        0.0,
        0.0,
        0.0,
        0.0,
        0,
    )


@pytest.mark.parametrize(
    ("probabilities", "targets", "message"),
    [
        (
            [np.array([1.0, 0.0])],
            [],
            "same length",
        ),
        (
            [np.array([1.0, 0.0])],
            [2],
            "index out of range",
        ),
        (
            [np.array([1.0, 0.0])],
            [np.array([1.2, -0.2])],
            "negative probability",
        ),
        (
            [np.array([1.0, 0.0])],
            [np.array([0.0, 0.0])],
            "no positive mass",
        ),
        (
            [np.array([1.0, 0.0])],
            [np.array([0.5, 0.25, 0.25])],
            "shape does not match",
        ),
        (
            [np.array([0.0, 0.0])],
            [0],
            "no positive mass",
        ),
        (
            [np.array([-1.0, -2.0])],
            [0],
            "no positive mass",
        ),
    ],
)
def test_invalid_inputs_are_rejected(
    probabilities,
    targets,
    message,
):
    with pytest.raises(
        ValueError,
        match=message,
    ):
        multiclass_metrics(
            probabilities,
            targets,
        )


def test_unnormalized_soft_target_is_normalized():
    metrics = multiclass_metrics(
        [np.array([0.8, 0.2])],
        [np.array([3.0, 1.0])],
    )
    assert metrics.accuracy == pytest.approx(0.75)
    assert metrics.brier == pytest.approx(0.005)
    assert metrics.ece == pytest.approx(0.05)


def test_probability_vector_is_renormalized():
    metrics = multiclass_metrics(
        [np.array([2.0, 1.0])],
        [0],
    )
    assert metrics.accuracy == 1.0
    assert metrics.nll == pytest.approx(
        float(-np.log(2.0 / 3.0))
    )
    assert metrics.brier == pytest.approx(2.0 / 3.0**2)
    assert metrics.ece == pytest.approx(1.0 / 3.0)


def test_empty_ece_is_zero():
    assert (
        expected_calibration_error(
            np.array([]),
            np.array([]),
        )
        == 0.0
    )


def test_perfectly_calibrated_predictions_have_zero_ece():
    assert (
        expected_calibration_error(
            np.array([0.2, 0.7]),
            np.array([0.2, 0.7]),
        )
        == pytest.approx(0.0)
    )


def test_last_ece_bin_includes_confidence_one():
    assert (
        expected_calibration_error(
            np.array([1.0]),
            np.array([0.0]),
        )
        == pytest.approx(1.0)
    )
