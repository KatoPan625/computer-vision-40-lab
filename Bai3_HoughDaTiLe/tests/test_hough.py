import numpy as np
import pytest

from hough import (
    HoughAccumulator,
    canny_edges,
    find_peaks,
    hough_accumulate,
    hough_multiscale,
)
from hough_experiments import match_lines, prepare_data


def test_accumulator_matches_direct_votes():
    edges = np.zeros((4, 6), dtype=bool)
    edges[1, 2] = edges[3, 5] = True
    A, thetas, rhos = hough_accumulate(edges, (0, np.pi), (-8, 8), 8, 17)
    expected = np.zeros_like(A)
    for y, x in zip(*np.nonzero(edges)):
        for j, theta in enumerate(thetas):
            rho = x * np.cos(theta) + y * np.sin(theta)
            i = int(np.floor((rho - rhos[0]) / (rhos[1] - rhos[0]) + 0.5))
            expected[i, j] += 1
    np.testing.assert_array_equal(A, expected)
    assert A.dtype == np.int64 and A.shape == (17, 8)
    assert thetas[-1] < np.pi


def test_pdf_peak_call_uses_axis_metadata():
    edges = np.zeros((8, 9), dtype=bool)
    edges[:, 3] = True
    A, thetas, rhos = hough_accumulate(edges, (0, np.pi), (-15, 15), 180, 31)
    assert isinstance(A, np.ndarray)
    np.testing.assert_array_equal(A.thetas, thetas)
    np.testing.assert_array_equal(A.rhos, rhos)
    peaks = find_peaks(A, 1, smooth_sigma=0)
    assert peaks == [(3.0, 0.0, 8.0)]


def test_refinement_uses_global_pdf_rectangle_and_only_parent_voters(tmp_path):
    manifest = prepare_data(tmp_path)
    for case in manifest["synthetic"][:3]:
        with np.load(tmp_path / case["edge_file"]) as data:
            _, diagnostics = hough_multiscale(
                data["edges"], data["grad_dir"], n_levels=3, return_diagnostics=True
            )
            y, x = np.nonzero(data["edges"])
            for local in diagnostics["refinements"]:
                assert local["origin_xy"] == (0.0, 0.0)
                np.testing.assert_allclose(
                    local["rhos"][[0, -1]],
                    local["parent_rho"] + np.array([-1, 1]) * local["parent_dr"],
                )
                np.testing.assert_allclose(
                    local["thetas"][[0, -1]],
                    local["parent_theta"] + np.array([-1, 1]) * local["parent_dt"],
                )
                voters = np.asarray(local["voter_indices"])
                projection = x[voters] * np.cos(local["parent_theta"]) + y[
                    voters
                ] * np.sin(local["parent_theta"])
                assert np.all(
                    projection >= local["parent_rho"] - local["parent_dr"] / 2 - 1e-10
                )
                assert np.all(
                    projection < local["parent_rho"] + local["parent_dr"] / 2 + 1e-10
                )
                assert len(voters) == local["point_count"]


def test_gradient_wraps_at_zero_pi():
    edges = np.zeros((10, 10), dtype=bool)
    edges[4, 3] = True
    gradient = np.full(edges.shape, np.deg2rad(179.5))
    A, thetas, _ = hough_accumulate(edges, (0, np.pi), (-15, 15), 180, 31, gradient, 1)
    selected = np.flatnonzero(A.sum(axis=0))
    np.testing.assert_array_equal(selected, [0, 179])
    assert np.rad2deg(thetas[selected[0]]) == 0


def test_gradient_votes_match_brute_force_including_ninety_degree_tolerance():
    rng = np.random.default_rng(40)
    edges = rng.random((9, 13)) > 0.7
    gradient = rng.uniform(0, np.pi, edges.shape)
    gradient[edges] = np.linspace(0, np.pi, int(edges.sum()), endpoint=False)
    for tolerance in (5, 10, 90):
        A, thetas, rhos = hough_accumulate(
            edges, (0, np.pi), (-17, 17), 36, 69, gradient, tolerance
        )
        expected = np.zeros_like(np.asarray(A))
        for y, x in zip(*np.nonzero(edges)):
            for j, theta in enumerate(thetas):
                distance = abs((gradient[y, x] - theta + np.pi / 2) % np.pi - np.pi / 2)
                if distance <= np.deg2rad(tolerance) + 1e-12:
                    rho = x * np.cos(theta) + y * np.sin(theta)
                    i = int(np.floor((rho - rhos[0]) / (rhos[1] - rhos[0]) + 0.5))
                    expected[i, j] += 1
        np.testing.assert_array_equal(A, expected)


def test_empty_input_and_invalid_parameters():
    edges = np.zeros((5, 7), dtype=bool)
    A, _, _ = hough_accumulate(edges, (0, np.pi), (-10, 10), 180, 21)
    assert find_peaks(A, 4) == []
    assert hough_multiscale(edges, None) == []
    with pytest.raises(ValueError):
        hough_accumulate(edges, (0, np.pi), (-10, 10), 0, 21)
    with pytest.raises(ValueError):
        find_peaks(np.asarray(A), 2)
    with pytest.raises(ValueError):
        hough_accumulate(edges, (0, np.pi), (-10, 10), 180, 21, np.zeros((1, 1)), 5)
    with pytest.raises(ValueError):
        hough_multiscale(edges, None, n_levels=0)


def test_peak_nms_treats_seam_as_same_line():
    A = np.zeros((21, 180), dtype=np.int64)
    A[15, 0] = 20
    A[5, 179] = 19
    peaks = find_peaks(
        HoughAccumulator(
            A, np.linspace(-10, 10, 21), np.linspace(0, np.pi, 180, endpoint=False)
        ),
        3,
        smooth_sigma=0,
    )
    assert peaks == [(5.0, 0.0, 20.0)]


def test_multiscale_wraps_and_refines_known_synthetic_lines(tmp_path):
    manifest = prepare_data(tmp_path)
    for case in manifest["synthetic"][:3]:
        with np.load(tmp_path / case["edge_file"]) as arrays:
            lines, diagnostics = hough_multiscale(
                arrays["edges"],
                arrays["grad_dir"],
                n_levels=2,
                n_peaks=6,
                return_diagnostics=True,
            )
        truth = [(p["rho_px"], np.deg2rad(p["theta_deg"])) for p in case["lines"]]
        result = match_lines(lines, truth)
        assert result["missed_count"] == 0, (case["image_id"], lines)
        assert result["angle_error_deg"] <= 0.5
        assert diagnostics["stage"] == "coarse_global"
        assert diagnostics["refinements"]
        assert all(0 <= theta < np.pi for _, theta in lines)
        assert all(
            r["point_count"] <= int(arrays_count)
            for r in diagnostics["refinements"]
            for arrays_count in [case["edge_count"]]
        )


def test_canny_constant_and_vertical_edge():
    edges, direction = canny_edges(np.full((32, 32), 50, dtype=np.uint8))
    assert not edges.any()
    image = np.zeros((64, 64), dtype=np.uint8)
    image[:, 32:] = 255
    edges, direction = canny_edges(image)
    assert edges.dtype == bool and direction.dtype == np.float64
    assert edges.shape == direction.shape == image.shape
    assert edges[:, 29:35].sum() > 30
    assert np.isfinite(direction).all()
    assert np.all((direction >= 0) & (direction < np.pi))


def test_gradient_near_ninety_never_duplicates_voters():
    edges = np.zeros((3, 3), dtype=bool)
    edges[1, 1] = True
    gradient = np.full(edges.shape, np.pi / 2)
    A, _, _ = hough_accumulate(
        edges, (0, np.pi), (-5, 5), 180, 11, gradient, 89.99999999999
    )
    np.testing.assert_array_equal(A.sum(axis=0), np.ones(180, dtype=int))


@pytest.mark.parametrize("sigma", [0, 1])
def test_nonsymmetric_rho_axis_keeps_distinct_seam_peaks(sigma):
    values = np.zeros((21, 180), dtype=int)
    values[5, 0], values[15, 179] = 20, 19
    A = HoughAccumulator(values, np.arange(21), np.deg2rad(np.arange(180)))
    peaks = find_peaks(A, 2, smooth_sigma=sigma)
    assert peaks == [(5.0, 0.0, 20.0), (15.0, np.deg2rad(179), 19.0)]


def test_refinement_membership_matches_parent_rounding():
    edges = np.zeros((94, 32), dtype=bool)
    edges[:, 13] = True
    lines, diagnostic = hough_multiscale(
        edges,
        None,
        n_levels=3,
        delta_rho_px=1.3,
        delta_theta_deg=5,
        n_peaks=1,
        smooth_sigma=0,
        return_diagnostics=True,
    )
    assert len(diagnostic["refinements"]) == 2
    first = diagnostic["refinements"][0]
    assert first["point_count"] == diagnostic["coarse_peaks"][0][2] == 94
    np.testing.assert_array_equal(first["voter_indices"], np.arange(94))
    assert abs(lines[0][0] - 13) < 0.1


def test_nonsymmetric_seam_nms_rejects_ridge_shoulder():
    values = np.zeros((21, 180), dtype=int)
    values[2, 0], values[4, 0], values[1, 179] = 20, 21, 19
    A = HoughAccumulator(values, np.arange(21), np.deg2rad(np.arange(180)))
    assert find_peaks(A, 3, smooth_sigma=0) == [(4.0, 0.0, 21.0)]
