"""Tests for experiment support only; no Hough implementation is tested/reviewed."""

import importlib
import json

import numpy as np
import pytest
from PIL import Image


def test_output_peak_metric_uses_identical_windows_at_final_line_positions(support):
    edges = np.zeros((64, 64), dtype=bool)
    edges[:, 20] = True
    result = support.output_peak_background_ratio(edges, None, [(20, 0)])
    assert result["stage"] == "output_common_local"
    assert result["windows"][0]["A"].shape == (21, 17)
    assert result["peak_mean"] == 64
    assert result["peak_background_ratio"] > 1
    displaced = support.output_peak_background_ratio(edges, None, [(22, 0)])
    assert displaced["peak_mean"] == 0
    assert (
        support.output_peak_background_ratio(edges, None, [])["peak_background_ratio"]
        is None
    )


@pytest.fixture
def support():
    # A missing support module is the expected initial failure in the red run.
    try:
        return importlib.import_module("hough_experiments")
    except ModuleNotFoundError:
        pytest.fail("The experiment support has not been implemented yet")


def test_matching_wraps_theta_and_flips_rho_for_equivalent_lines(support):
    truth = [(100.0, 0.0), (30.0, np.deg2rad(60))]
    result = support.match_lines([(-100.0, np.pi), (30.0, np.deg2rad(60))], truth)
    assert result["matched_count"] == 2
    assert result["angle_error_deg"] == pytest.approx(0)
    result = support.match_lines([(-100.0, np.deg2rad(179.5))], truth)
    assert result["matched_count"] == 1
    assert result["angle_error_deg"] == pytest.approx(0.5)
    assert result["missed_count"] == 1


def test_matching_reports_misses_extras_and_no_match_as_missing_error(support):
    result = support.match_lines([(20, 0), (200, 0)], [(20, 0), (60, 0)])
    assert (
        result["gt_count"],
        result["matched_count"],
        result["missed_count"],
        result["false_count"],
    ) == (2, 1, 1, 1)
    assert result["angle_error_deg"] == 0
    empty = support.match_lines([], [(20, 0)])
    assert empty["angle_error_deg"] is None
    assert empty["missed_count"] == 1
    extra = support.match_lines([(20, 0)], [])
    assert extra["false_count"] == 1


def test_matching_finds_two_valid_matches_when_greedy_would_find_one(support):
    result = support.match_lines([(2, 0), (-3, 0)], [(0, 0), (5, 0)], rho_tol_px=4)
    assert result["matched_count"] == 2


def test_peak_ratio_excludes_physical_neighborhood_and_reports_zero_background(support):
    A = np.ones((5, 5))
    A[2, 2] = 10
    result = support.peak_background_ratio(
        A, np.arange(5.0), np.arange(5.0), [(2, 2)], rho_radius_px=0, theta_radius_deg=0
    )
    assert result["peak_background_ratio"] == 10
    assert result["background_mean"] == 1
    zeros = A * 0
    zeros[2, 2] = 10
    result = support.peak_background_ratio(
        zeros,
        np.arange(5.0),
        np.arange(5.0),
        [(2, 2)],
        rho_radius_px=0,
        theta_radius_deg=0,
    )
    assert np.isinf(result["peak_background_ratio"])
    assert (
        support.peak_background_ratio(
            A, np.arange(5.0), np.arange(5.0), [], rho_radius_px=0, theta_radius_deg=0
        )["peak_background_ratio"]
        is None
    )


def test_dataset_is_reproducible_and_ground_truth_matches_segment_geometry(
    support, tmp_path
):
    support.prepare_data(tmp_path)
    manifest = json.loads(
        (tmp_path / "hough_manifest.json").read_text(encoding="utf-8")
    )
    noisy = np.load(tmp_path / "hough_long_short_noisy.npz")
    first_edges = noisy["edges"].copy()
    first_image = np.array(Image.open(tmp_path / "hough_long_short_noisy.png"))
    noisy.close()
    support.prepare_data(tmp_path)
    assert np.array_equal(
        first_image, np.array(Image.open(tmp_path / "hough_long_short_noisy.png"))
    )
    with np.load(tmp_path / "hough_long_short_noisy.npz") as data:
        assert np.array_equal(first_edges, data["edges"])
        assert data["edges"].dtype == np.bool_
        assert data["grad_dir"].dtype == np.float64
        assert data["edges"].shape == data["grad_dir"].shape == (384, 512)
        assert np.all((data["grad_dir"] >= 0) & (data["grad_dir"] < np.pi))
    for case in manifest["synthetic"]:
        for line in case["lines"]:
            p = np.asarray(line["endpoints_xy"])
            assert np.all((p[:, 0] >= 0) & (p[:, 0] < 512))
            assert np.all((p[:, 1] >= 0) & (p[:, 1] < 384))
            assert np.linalg.norm(p[1] - p[0]) == pytest.approx(line["length_px"])
            theta = np.deg2rad(line["theta_deg"])
            assert np.allclose(p @ [np.cos(theta), np.sin(theta)], line["rho_px"])


def test_timing_separates_warmup_and_records_all_measured_runs(support):
    calls = []

    def operation():
        calls.append(1)
        return len(calls)

    result, timing = support.benchmark(operation, repeat_count=5)
    assert len(calls) == 6
    assert result == 6
    assert len(timing["runtime_samples_ms"]) == 5
    assert timing["runtime_median_ms"] >= 0
    assert timing["runtime_spread_ms"] >= 0
    with pytest.raises(ValueError):
        support.benchmark(operation, repeat_count=4)


def test_peak_exclusion_flips_rho_across_zero_pi_boundary(support):
    A = np.ones((3, 3))
    A[2, 0] = 10
    A[0, 2] = 10
    result = support.peak_background_ratio(
        A,
        [-10.0, 0.0, 10.0],
        np.deg2rad([0.0, 90.0, 179.5]),
        [(10, 0)],
        rho_radius_px=1,
        theta_radius_deg=1,
    )
    assert result["background_mean"] == 1
    assert result["background_cell_count"] == 7


def test_proposed_comparison_uses_same_gradient_and_e4_changes_only_toggle(support):
    rows = support.proposed_plan(["hough_long_short"])
    comparison = [r for r in rows if r["experiment_id"] == "E3"]
    assert len(comparison) == 3
    assert all(r["use_gradient"] and r["delta_deg"] == 10 for r in comparison)
    off, on = [r for r in rows if r["experiment_id"] == "E4"]
    assert off["use_gradient"] is False and on["use_gradient"] is True
    for key in (
        "requested_delta_theta_deg",
        "requested_delta_rho_px",
        "nms_radius",
        "smooth_sigma",
    ):
        assert off[key] == on[key]
