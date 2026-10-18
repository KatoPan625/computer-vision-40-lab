"""AI-assisted checks: smoothing mass/phase, shared Canny and honest misses."""

import numpy as np
import pytest


def test_three_box_impulse_has_unit_mass_and_predicted_variance():
    from src import box_gaussian_experiment as experiment

    widths = experiment.box_widths(3.0)
    image = np.zeros((81, 81))
    image[40, 40] = 1
    smoothed = experiment.smooth_three_boxes(image, widths)
    y, x = np.indices(image.shape)
    assert all(w >= 1 and w % 2 == 1 for w in widths) and len(widths) == 3
    np.testing.assert_allclose(smoothed.sum(), 1, atol=1e-12)
    np.testing.assert_allclose(np.sum(smoothed * x), 40, atol=1e-12)
    np.testing.assert_allclose(np.sum(smoothed * y), 40, atol=1e-12)
    expected_variance = sum((w * w - 1) / 12 for w in widths)
    np.testing.assert_allclose(
        np.sum(smoothed * (x - 40) ** 2), expected_variance, atol=1e-10
    )


def test_both_smoothers_preserve_constant_image_at_borders():
    from src import box_gaussian_experiment as experiment

    image = np.full((21, 25), 123.0)
    for result in [
        experiment.smooth_gaussian(image, 2),
        experiment.smooth_three_boxes(image, experiment.box_widths(2)),
    ]:
        np.testing.assert_allclose(result, image, atol=1e-10)


def test_shared_canny_localizes_interior_step_without_border_artifact():
    from src import box_gaussian_experiment as experiment

    image = np.full((80, 100), 40.0)
    image[:, 50:] = 200.0
    smooth = experiment.smooth_gaussian(image, 2)
    edges = experiment.canny_from_smoothed(smooth)
    _y, x = np.nonzero(edges[12:-12, 12:-12])
    assert len(x) >= 50
    assert np.max(np.abs((x + 12) - 49.5)) <= 1


def test_edge_metrics_penalize_misses_and_false_positives():
    from src import box_gaussian_experiment as experiment

    gt = np.column_stack((np.arange(5, 15), np.full(10, 10.0)))
    lines = [(0.0, 1.0, 10.0)]  # signed distance in (y,x) order
    empty = np.zeros((20, 20), dtype=bool)
    missed = experiment.edge_metrics(empty, gt, lines, margin=2)
    assert missed["recall_1px"] == 0 and missed["missed_gt_points"] == 10
    assert np.isnan(missed["mean_gt_detected_distance_px"])
    shifted = empty.copy()
    shifted[5:15, 12] = True
    shifted_metrics = experiment.edge_metrics(shifted, gt, lines, margin=2)
    assert shifted_metrics["recall_1px"] == 0
    assert shifted_metrics["precision_1px"] == 0
    assert shifted_metrics["mean_gt_detected_distance_px"] == 2
    perfect = empty.copy()
    perfect[5:15, 10] = True
    metrics = experiment.edge_metrics(perfect, gt, lines, margin=2)
    assert metrics["recall_1px"] == metrics["precision_1px"] == 1
    assert metrics["mean_detected_gt_distance_px"] == 0


def test_constant_white_roundoff_does_not_create_edges():
    from src import box_gaussian_experiment as experiment

    assert not experiment.canny_from_smoothed(np.full((30, 40), 255 + 1e-12)).any()


def test_hysteresis_keeps_connected_weak_edge_and_rejects_isolated_one():
    from src import box_gaussian_experiment as experiment

    image = np.full((100, 90), 40.0)
    amplitude = np.zeros(100)
    amplitude[:24] = 40
    # A taper keeps the weak ridge connected through NMS; a contrast jump
    # creates a corner/gap and would test NMS topology instead of hysteresis.
    amplitude[24:48] = np.linspace(40, 8, 24)
    amplitude[48:64] = 8
    amplitude[76:] = 8
    image[:, 40:] += amplitude[:, None]
    edges = experiment.canny_from_smoothed(image)
    assert edges[52:60, 39:42].any()
    assert not edges[82:94, 39:42].any()


@pytest.mark.parametrize("sigma", [0, -1, np.nan, np.inf])
def test_invalid_sigma_rejected(sigma):
    from src import box_gaussian_experiment as experiment

    with pytest.raises(ValueError):
        experiment.box_widths(sigma)
    with pytest.raises(ValueError):
        experiment.gaussian_kernel(sigma)
