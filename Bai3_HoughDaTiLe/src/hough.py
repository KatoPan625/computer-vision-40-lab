"""AI-assisted NumPy Hough implementation; see HOUGH_AI_COMPLETION.md."""

from collections import deque

import numpy as np

from convolve2d_numpy import convolve2d


class HoughAccumulator(np.ndarray):
    """An ndarray carrying the physical axes needed by the PDF's find_peaks API."""

    def __new__(cls, values, rhos, thetas):
        result = np.asarray(values).view(cls)
        result.rhos = np.asarray(rhos, dtype=float)
        result.thetas = np.asarray(thetas, dtype=float)
        return result

    def __array_finalize__(self, source):
        self.rhos = getattr(source, "rhos", None)
        self.thetas = getattr(source, "thetas", None)


def _gaussian(sigma):
    radius = max(1, int(np.ceil(3 * sigma)))
    x = np.arange(-radius, radius + 1, dtype=float)
    g = np.exp(-x * x / (2 * sigma * sigma))
    g /= g.sum()
    return np.outer(g, g)


def _edge_points(edges, grad_dir):
    edges = np.asarray(edges)
    if edges.ndim != 2 or edges.size == 0 or edges.dtype != np.bool_:
        raise ValueError("edges must be a nonempty 2D bool array")
    y, x = np.nonzero(edges)
    if grad_dir is None:
        return x, y, None
    gradient = np.asarray(grad_dir, dtype=float)
    if gradient.shape != edges.shape or not np.isfinite(gradient).all():
        raise ValueError("grad_dir must be finite and have edges.shape")
    return x, y, gradient[y, x] % np.pi


def _accumulate_points(x, y, gradient, thetas, rhos, delta_deg):
    A = np.zeros((len(rhos), len(thetas)), dtype=np.int64)
    dr = rhos[1] - rhos[0]
    if gradient is not None:
        if delta_deg is None or not np.isfinite(delta_deg) or not 0 < delta_deg <= 90:
            raise ValueError("delta_deg must be in (0, 90] when gradient is provided")
        delta = np.deg2rad(delta_deg)
        order = np.argsort(gradient)
        gradient, x, y = gradient[order], x[order], y[order]
    for j, theta in enumerate(thetas):
        px, py = x, y
        if gradient is not None and delta < np.pi / 2 - 1e-12:
            lower, upper = theta % np.pi - delta, theta % np.pi + delta

            def section(a, b):
                start = np.searchsorted(gradient, a - 1e-12, side="left")
                end = np.searchsorted(gradient, b + 1e-12, side="right")
                return x[start:end], y[start:end]

            if lower <= 1e-12:
                x1, y1 = section(0, upper)
                x2, y2 = section(lower + np.pi, np.pi)
                px, py = np.concatenate((x1, x2)), np.concatenate((y1, y2))
            elif upper >= np.pi - 1e-12:
                x1, y1 = section(lower, np.pi)
                x2, y2 = section(0, upper - np.pi)
                px, py = np.concatenate((x1, x2)), np.concatenate((y1, y2))
            else:
                px, py = section(lower, upper)
        if len(px) == 0:
            continue
        votes = px * np.cos(theta) + py * np.sin(theta)
        indices = np.floor((votes - rhos[0]) / dr + 0.5).astype(np.int64)
        valid = (indices >= 0) & (indices < len(rhos))
        A[:, j] = np.bincount(indices[valid], minlength=len(rhos))
    return A


def hough_accumulate(
    edges, theta_range, rho_range, n_theta, n_rho, grad_dir=None, delta_deg=None
):
    """Return (A, thetas, rhos); theta excludes upper endpoint, rho includes it.

    A[rho_index, theta_index] contains int64 nearest-bin vote counts.
    Coordinates: top-left origin, x=column, y=row, theta in radians.
    """
    x, y, gradient = _edge_points(edges, grad_dir)
    for count in (n_theta, n_rho):
        if not isinstance(count, (int, np.integer)) or isinstance(count, bool):
            raise TypeError("bin counts must be integers")
    if n_theta < 2 or n_rho < 2:
        raise ValueError("at least two bins on each axis are required")
    for bounds in (theta_range, rho_range):
        if len(bounds) != 2 or not np.isfinite(bounds).all() or bounds[1] <= bounds[0]:
            raise ValueError("ranges must have two finite increasing endpoints")
    if theta_range[1] - theta_range[0] > np.pi + 1e-12:
        raise ValueError("theta range cannot exceed pi")
    thetas = np.linspace(*theta_range, n_theta, endpoint=False)
    rhos = np.linspace(*rho_range, n_rho)
    A = _accumulate_points(x, y, gradient, thetas, rhos, delta_deg)
    return HoughAccumulator(A, rhos, thetas), thetas, rhos


def _pad_theta(score, rhos, pad, periodic):
    if not periodic:
        return np.pad(score, ((0, 0), (pad, pad)))
    symmetric = np.allclose(rhos, -rhos[::-1])
    score = np.pad(score, ((pad, pad), (0, 0)))
    rhos = rhos[0] + np.arange(-pad, len(rhos) + pad) * (rhos[1] - rhos[0])
    indices = np.arange(-pad, score.shape[1] + pad)
    extended = score[:, indices % score.shape[1]].copy()
    flip = (indices // score.shape[1]) % 2 != 0
    if symmetric:
        extended[:, flip] = extended[::-1, flip]
    else:
        # Across the theta seam, evaluate at -rho; absent rho support is zero.
        for j in np.flatnonzero(flip):
            extended[:, j] = np.interp(-rhos, rhos, extended[:, j], left=0, right=0)
    return extended


def find_peaks(A, n_peaks, nms_radius=3, smooth_sigma=1.0):
    """Return physical (rho, theta, raw_votes), sorted by decreasing raw votes.

    A carries its axes from hough_accumulate, retaining the exact PDF signature.
    Smoothing ranks candidates; NMS uses bin units and flips rho across 0/pi.
    No positive candidate returns []. Inputs are never modified.
    """
    rhos, thetas = getattr(A, "rhos", None), getattr(A, "thetas", None)
    if rhos is None or thetas is None:
        raise ValueError(
            "A must carry its physical axes; use hough_accumulate or HoughAccumulator"
        )
    A = np.asarray(A)
    rhos, thetas = np.asarray(rhos, dtype=float), np.asarray(thetas, dtype=float)
    if (
        rhos.ndim != 1
        or thetas.ndim != 1
        or len(rhos) < 2
        or len(thetas) < 2
        or A.shape != (len(rhos), len(thetas))
        or not np.isfinite(A).all()
        or (A < 0).any()
        or not np.isfinite(rhos).all()
        or not np.isfinite(thetas).all()
        or not (np.diff(rhos) > 0).all()
        or not (np.diff(thetas) > 0).all()
    ):
        raise ValueError("invalid accumulator or physical axes")
    if (
        not isinstance(n_peaks, (int, np.integer))
        or n_peaks < 0
        or not isinstance(nms_radius, (int, np.integer))
        or nms_radius < 0
        or not np.isfinite(smooth_sigma)
        or smooth_sigma < 0
    ):
        raise ValueError("invalid peak parameters")
    dr, dt = rhos[1] - rhos[0], thetas[1] - thetas[0]
    if not np.allclose(np.diff(rhos), dr) or not np.allclose(np.diff(thetas), dt):
        raise ValueError("axes must be uniformly spaced")
    periodic = np.isclose(dt * len(thetas), np.pi)
    score = A.astype(float)
    if smooth_sigma > 0:
        kernel = _gaussian(smooth_sigma)
        pad = kernel.shape[0] // 2
        if periodic:
            extended = _pad_theta(score, rhos, pad, periodic)
            score = convolve2d(extended, kernel)[pad:-pad, pad:-pad]
        else:
            score = convolve2d(score, kernel)
    score[A < 1] = 0
    if nms_radius > 0:
        # Detect local maxima before greedy suppression so ridge shoulders do not become peaks.
        pad = nms_radius
        extended = np.pad(score, ((pad, pad), (0, 0)))
        maximum = np.zeros_like(score)
        for shift in range(2 * pad + 1):
            np.maximum(maximum, extended[shift : shift + len(rhos), :], out=maximum)
        if periodic:
            if np.allclose(rhos, -rhos[::-1]):
                mirrored = maximum[::-1, :]
            else:
                # Take exact physical neighborhoods before mapping across the seam.
                mirrored = np.zeros_like(score)
                for i, rho in enumerate(rhos):
                    low = np.searchsorted(rhos, -rho - pad * dr - 1e-12)
                    high = np.searchsorted(rhos, -rho + pad * dr + 1e-12, side="right")
                    if high > low:
                        mirrored[i] = score[low:high].max(axis=0)
            extended = maximum[
                :, np.arange(-pad, len(thetas) + pad) % len(thetas)
            ].copy()
            indices = np.arange(-pad, len(thetas) + pad)
            flip = (indices // len(thetas)) % 2 != 0
            extended[:, flip] = mirrored[:, indices[flip] % len(thetas)]
        else:
            extended = np.pad(maximum, ((0, 0), (pad, pad)))
        maximum = np.zeros_like(score)
        for shift in range(2 * pad + 1):
            np.maximum(maximum, extended[:, shift : shift + len(thetas)], out=maximum)
        score[score < maximum] = 0
    peaks = []
    for _ in range(n_peaks):
        j, i = np.unravel_index(np.argmax(score.T), score.T.shape)
        if score[i, j] <= 0:
            break
        rho, theta = rhos[i], thetas[j]
        peaks.append((float(rho), float(theta), float(A[i, j])))
        angle_distance = np.abs(thetas - theta)
        rho_centers = np.full(len(thetas), rho)
        if periodic:
            angle_distance = np.abs((thetas - theta + np.pi / 2) % np.pi - np.pi / 2)
            rho_centers[np.cos(thetas - theta) < 0] *= -1
        suppress = (np.abs(rhos[:, None] - rho_centers) <= nms_radius * dr + 1e-12) & (
            angle_distance[None, :] <= nms_radius * dt + 1e-12
        )
        score[suppress] = 0
    return sorted(peaks, key=lambda peak: peak[2], reverse=True)


def hough_multiscale(
    edges,
    grad_dir,
    n_levels=2,
    refine_factor=8,
    *,
    n_peaks=8,
    delta_theta_deg=1.0,
    delta_rho_px=2.0,
    delta_deg=10.0,
    nms_radius=3,
    smooth_sigma=1.0,
    return_diagnostics=False,
):
    """Coarse-to-fine Hough; default output is [(rho_px, theta_rad), ...].

    n_levels includes the coarse level. Each refinement reuses only points
    that voted into its parent bin (including the gradient constraint).
    return_diagnostics=True additionally returns raw coarse/local accumulators.
    Local theta axes are unwrapped; final lines are canonicalized to [0, pi).
    """
    x, y, gradient = _edge_points(edges, grad_dir)
    if (
        not isinstance(n_levels, (int, np.integer))
        or n_levels < 1
        or not isinstance(refine_factor, (int, np.integer))
        or refine_factor < 2
        or not np.isfinite(delta_theta_deg)
        or not 0 < delta_theta_deg < 90
        or not np.isfinite(delta_rho_px)
        or delta_rho_px <= 0
    ):
        raise ValueError("invalid multiscale parameters")
    D = float(np.ceil(np.hypot(*edges.shape)))
    n_theta = max(2, int(np.ceil(180 / delta_theta_deg)))
    half_bins = max(1, int(np.ceil(D / delta_rho_px)))
    rho_extent = (half_bins - 0.5) * delta_rho_px
    A, thetas, rhos = hough_accumulate(
        edges,
        (0, np.pi),
        (-rho_extent, rho_extent),
        n_theta,
        2 * half_bins,
        grad_dir,
        delta_deg,
    )
    peaks = find_peaks(A, n_peaks, nms_radius, smooth_sigma)
    diagnostics = {
        "A": A,
        "thetas": thetas,
        "rhos": rhos,
        "coarse_peaks": peaks,
        "stage": "coarse_global",
        "refinements": [],
    }
    lines = []
    for candidate, (rho, theta, _) in enumerate(peaks):
        px, py, pg = x, y, gradient
        voter_indices = np.arange(len(x))
        dr, dt = rhos[1] - rhos[0], thetas[1] - thetas[0]
        parent_rhos = rhos
        for level in range(1, n_levels):
            projection = px * np.cos(theta) + py * np.sin(theta)
            # Use the accumulator's exact bin rule to avoid losing boundary voters.
            indices = np.floor((projection - parent_rhos[0]) / dr + 0.5)
            support = indices == np.argmin(np.abs(parent_rhos - rho))
            if pg is not None:
                distance = np.abs((pg - theta + np.pi / 2) % np.pi - np.pi / 2)
                support &= distance <= np.deg2rad(delta_deg) + 1e-12
            px, py = px[support], py[support]
            voter_indices = voter_indices[support]
            if pg is not None:
                pg = pg[support]
            if len(px) == 0:
                break
            parent_rho, parent_theta, parent_dr, parent_dt = rho, theta, dr, dt
            local_theta = np.linspace(theta - dt, theta + dt, 2 * refine_factor + 1)
            local_rho = np.linspace(rho - dr, rho + dr, 2 * refine_factor + 1)
            local_A = _accumulate_points(px, py, pg, local_theta, local_rho, delta_deg)
            maximum = local_A.max()
            tied = np.argwhere(local_A == maximum)
            center = refine_factor
            i, j = tied[np.argmin(((tied - center) ** 2).sum(axis=1))]
            theta = float(local_theta[j])
            rho = float(local_rho[i])
            diagnostics["refinements"].append(
                {
                    "candidate": candidate,
                    "level": level,
                    "A": local_A,
                    "thetas": local_theta,
                    "rhos": local_rho,
                    "rho": rho,
                    "theta": theta,
                    "point_count": len(px),
                    "origin_xy": (0.0, 0.0),
                    "parent_rho": parent_rho,
                    "parent_theta": parent_theta,
                    "parent_dr": parent_dr,
                    "parent_dt": parent_dt,
                    "voter_indices": voter_indices.copy(),
                    "local_peak_rho": float(local_rho[i]),
                }
            )
            parent_rhos = local_rho
            dr, dt = local_rho[1] - local_rho[0], local_theta[1] - local_theta[0]
        turns = int(np.floor(theta / np.pi))
        canonical = (float(rho * (-1 if turns % 2 else 1)), float(theta % np.pi))
        if not any(
            abs((canonical[1] - t + np.pi / 2) % np.pi - np.pi / 2) < 1e-8
            and abs(canonical[0] * (1 if np.cos(canonical[1] - t) >= 0 else -1) - r)
            < 1e-8
            for r, t in lines
        ):
            lines.append(canonical)
    return (lines, diagnostics) if return_diagnostics else lines


def canny_edges(img, sigma=1.0, low_ratio=0.4, high_percentile=85):
    """NumPy Canny preprocessing: Gaussian, Sobel, four-direction NMS, hysteresis.

    This is AI-written preprocessing, not OpenCV Canny. Thresholds are derived
    from positive NMS magnitudes; sigma and thresholds must be reported.
    """
    image = np.asarray(img, dtype=float)
    if image.ndim != 2 or min(image.shape) < 3 or not np.isfinite(image).all():
        raise ValueError("img must be a finite 2D image at least 3x3")
    if (
        not np.isfinite(sigma)
        or sigma <= 0
        or not 0 < low_ratio < 1
        or not 0 < high_percentile <= 100
    ):
        raise ValueError("invalid Canny parameters")
    kernel = _gaussian(sigma)
    pad = kernel.shape[0] // 2
    smooth = convolve2d(np.pad(image, pad, mode="reflect"), kernel)[pad:-pad, pad:-pad]
    sobel = np.array([[1, 0, -1], [2, 0, -2], [1, 0, -1]], dtype=float)
    gx = convolve2d(np.pad(smooth, 1, mode="reflect"), sobel)[1:-1, 1:-1]
    gy = convolve2d(np.pad(smooth, 1, mode="reflect"), sobel.T)[1:-1, 1:-1]
    magnitude = np.hypot(gx, gy)
    direction = np.arctan2(gy, gx) % np.pi
    sector = ((np.rad2deg(direction) + 22.5) // 45).astype(int) % 4
    padded = np.pad(magnitude, 1)
    h, w = image.shape
    thin = np.zeros_like(magnitude)
    for q, (dy, dx) in enumerate(((0, 1), (1, 1), (1, 0), (1, -1))):
        before = padded[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w]
        after = padded[1 - dy : 1 - dy + h, 1 - dx : 1 - dx + w]
        keep = (sector == q) & (magnitude >= before) & (magnitude > after)
        thin[keep] = magnitude[keep]
    thin[[0, -1], :] = 0
    thin[:, [0, -1]] = 0
    positive = thin[thin > 1e-9]
    if positive.size == 0:
        return np.zeros(image.shape, dtype=bool), direction
    high = float(np.percentile(positive, high_percentile))
    weak, edges = thin >= high * low_ratio, thin >= high
    queue = deque(zip(*np.nonzero(edges)))
    while queue:
        y, x = queue.popleft()
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                yy, xx = y + dy, x + dx
                if 0 <= yy < h and 0 <= xx < w and weak[yy, xx] and not edges[yy, xx]:
                    edges[yy, xx] = True
                    queue.append((yy, xx))
    return edges, direction
