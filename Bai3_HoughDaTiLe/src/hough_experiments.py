"""AI-assisted data and experiment utilities; contains no Hough core algorithm.

Use with Bai3_HoughDaTiLe.ipynb and its verbatim AI declarations.
"""

import csv
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw


def prepare_data(folder="data"):
    """Save geometric ground truth BEFORE rasterizing deterministic test images."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    specifications = [
        ("hough_near_0005", [(0.5, (140, 192), 320)], None),
        ("hough_near_1795", [(179.5, (350, 192), 320)], None),
        ("hough_long_short", [(35, (150, 190), 300), (110, (400, 100), 35)], None),
        ("hough_long_short_noisy", [(35, (150, 190), 300), (110, (400, 100), 35)], 40),
        (
            "hough_mixed_oblique",
            [(35.37, (160, 210), 320), (110.63, (410, 90), 30)],
            None,
        ),
    ]
    cases = []
    for image_id, segments, seed in specifications:
        lines = []
        for i, (theta_deg, center, length) in enumerate(segments):
            theta = np.deg2rad(theta_deg)
            normal = np.array([np.cos(theta), np.sin(theta)])
            tangent = np.array([-np.sin(theta), np.cos(theta)])
            endpoints = np.array(center) + np.array([[-1], [1]]) * length / 2 * tangent
            if not (
                np.all((endpoints[:, 0] >= 0) & (endpoints[:, 0] < 512))
                and np.all((endpoints[:, 1] >= 0) & (endpoints[:, 1] < 384))
            ):
                raise ValueError("Synthetic segment lies outside the image")
            lines.append(
                {
                    "line_id": f"line_{i + 1}",
                    "rho_px": float(np.dot(center, normal)),
                    "theta_deg": theta_deg,
                    "length_px": length,
                    "center_xy": list(center),
                    "endpoints_xy": endpoints.tolist(),
                }
            )
        cases.append(
            {
                "image_id": image_id,
                "image_file": f"{image_id}.png",
                "edge_file": f"{image_id}.npz",
                "height": 384,
                "width": 512,
                "seed": seed,
                "background_u8": 20,
                "line_u8": 240,
                "line_width_px": 1,
                "intensity_noise_sigma": 15 if seed is not None else 0,
                "spurious_edge_count": 120 if seed is not None else 0,
                "edge_source": "synthetic_rasterized_segments_and_seeded_outliers",
                "gradient_source": "ideal_line_normals_with_random_outlier_directions",
                "lines": lines,
            }
        )

    columns = ["image_id", "line_id", "rho_px", "theta_deg", "length_px"]
    with (folder / "hough_gt.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for case in cases:
            for line in case["lines"]:
                writer.writerow(
                    {
                        key: case["image_id"] if key == "image_id" else line[key]
                        for key in columns
                    }
                )

    for case in cases:
        edges = np.zeros((384, 512), dtype=bool)
        grad_dir = np.zeros((384, 512), dtype=np.float64)
        for line in case["lines"]:
            mask = Image.new("L", (512, 384))
            ImageDraw.Draw(mask).line(
                [tuple(p) for p in line["endpoints_xy"]], fill=255, width=1
            )
            segment = np.asarray(mask) > 0
            if np.any(edges & segment):
                raise ValueError("Ambiguous ideal normal at intersecting segments")
            edges |= segment
            grad_dir[segment] = np.deg2rad(line["theta_deg"])
        pixels = np.where(edges, 240, 20).astype(float)
        if case["seed"] is not None:
            rng = np.random.default_rng(case["seed"])
            pixels += rng.normal(0, case["intensity_noise_sigma"], pixels.shape)
            locations = rng.choice(
                np.flatnonzero(~edges), case["spurious_edge_count"], replace=False
            )
            edges.flat[locations] = True
            grad_dir.flat[locations] = rng.uniform(0, np.pi, len(locations))
            pixels.flat[locations] = 240
        Image.fromarray(np.clip(np.rint(pixels), 0, 255).astype(np.uint8)).save(
            folder / case["image_file"]
        )
        np.savez_compressed(folder / case["edge_file"], edges=edges, grad_dir=grad_dir)
        case["edge_count"] = int(edges.sum())
        case["image_sha256"] = hashlib.sha256(
            (folder / case["image_file"]).read_bytes()
        ).hexdigest()

    manifest = {
        "coordinate_origin": "top_left",
        "theta": "normal_angle_degrees_in_metadata_radians_in_arrays",
        "synthetic": cases,
    }
    source = Path(__file__).resolve().parents[1] / "data" / "originals" / "sudoku.png"
    if source.exists():
        with Image.open(source) as image:
            gray = image.convert("L")
            gray.save(folder / "hough_real.png")
            manifest["real"] = {
                "image_id": "hough_real",
                "image_file": "hough_real.png",
                "width": gray.width,
                "height": gray.height,
                "source_file": "data/originals/sudoku.png",
                "source_url": "https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/sudoku.png",
                "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                "preparation": "Pillow convert L, no resize or crop",
                "edge_source": None,
                "gradient_source": None,
                "ground_truth": None,
                "status": "awaiting_group_approved_edges_and_gradient",
            }
    (folder / "hough_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return manifest


def _lines_array(lines):
    values = np.asarray(lines, dtype=float)
    if values.size == 0:
        return np.empty((0, 2))
    if values.ndim != 2 or values.shape[1] != 2 or not np.all(np.isfinite(values)):
        raise ValueError("Expected finite (rho_px, theta_rad) pairs")
    return values


def match_lines(predicted, truth, rho_tol_px=5.0, theta_tol_deg=2.0):
    """Maximum-cardinality one-to-one matching, then minimum normalized error."""
    if (
        not np.isfinite(rho_tol_px)
        or not np.isfinite(theta_tol_deg)
        or rho_tol_px <= 0
        or theta_tol_deg <= 0
    ):
        raise ValueError("Matching tolerances must be positive")
    predicted, truth = _lines_array(predicted), _lines_array(truth)
    candidates = []
    for rho, theta in truth:
        angles = np.rad2deg(
            np.abs((predicted[:, 1] - theta + np.pi / 2) % np.pi - np.pi / 2)
        )
        signs = np.where(np.cos(predicted[:, 1] - theta) >= 0, 1, -1)
        distances = np.abs(predicted[:, 0] * signs - rho)
        candidates.append(
            [
                (j, float(angles[j]), float(distances[j]))
                for j in range(len(predicted))
                if angles[j] <= theta_tol_deg and distances[j] <= rho_tol_px
            ]
        )

    best = []
    best_cost = float("inf")

    # shortcut: exhaustive matching is for the tiny synthetic GT sets; use an assignment solver for large annotated datasets.
    def search(i, used, pairs, cost):
        nonlocal best, best_cost
        if i == len(truth):
            if len(pairs) > len(best) or (len(pairs) == len(best) and cost < best_cost):
                best, best_cost = list(pairs), cost
            return
        search(i + 1, used, pairs, cost)
        for j, angle, distance in candidates[i]:
            if j not in used:
                search(
                    i + 1,
                    used | {j},
                    pairs
                    + [
                        {
                            "gt_index": i,
                            "pred_index": j,
                            "angle_error_deg": angle,
                            "rho_error_px": distance,
                        }
                    ],
                    cost + angle / theta_tol_deg + distance / rho_tol_px,
                )

    search(0, set(), [], 0)
    return {
        "gt_count": len(truth),
        "matched_count": len(best),
        "missed_count": len(truth) - len(best),
        "false_count": len(predicted) - len(best),
        "angle_error_deg": float(np.mean([p["angle_error_deg"] for p in best]))
        if best
        else None,
        "matches": best,
    }


def peak_background_ratio(
    A, rhos, thetas, peaks, rho_radius_px=5.0, theta_radius_deg=2.0
):
    """Measure RAW accumulator: mean peak cell / mean non-excluded background."""
    A, rhos, thetas = np.asarray(A), np.asarray(rhos), np.asarray(thetas)
    if (
        A.shape != (len(rhos), len(thetas))
        or A.size == 0
        or not np.all(np.isfinite(A))
        or np.any(A < 0)
        or not np.all(np.isfinite(rhos))
        or not np.all(np.isfinite(thetas))
    ):
        raise ValueError("Invalid raw accumulator or physical coordinate axes")
    if (
        not np.isfinite(rho_radius_px)
        or not np.isfinite(theta_radius_deg)
        or rho_radius_px < 0
        or theta_radius_deg < 0
    ):
        raise ValueError("Exclusion radii cannot be negative")
    peaks = _lines_array(peaks)
    background = np.ones(A.shape, dtype=bool)
    heights = []
    for rho, theta in peaks:
        dtheta = np.abs((thetas - theta + np.pi / 2) % np.pi - np.pi / 2)
        signed_rho = np.where(np.cos(thetas - theta) >= 0, rho, -rho)
        distances = np.abs(rhos[:, None] - signed_rho[None, :])
        background &= ~(
            (distances <= rho_radius_px)
            & (np.rad2deg(dtheta)[None, :] <= theta_radius_deg)
        )
        j = int(np.argmin(dtheta))
        i = int(np.argmin(distances[:, j]))
        heights.append(float(A[i, j]))
    mean_background = float(A[background].mean()) if background.any() else None
    mean_peak = float(np.mean(heights)) if heights else None
    ratio = None
    if mean_peak is not None and mean_background is not None:
        if mean_background > 0:
            ratio = mean_peak / mean_background
        elif mean_peak > 0:
            ratio = float("inf")
    return {
        "peak_background_ratio": ratio,
        "peak_mean": mean_peak,
        "background_mean": mean_background,
        "background_cell_count": int(background.sum()),
        "accumulator_values": "raw",
    }


def benchmark(operation, repeat_count=5):
    """Time an already-bound operation; loading/plotting are outside this callable."""
    if repeat_count < 5:
        raise ValueError("At least five measured runs are required")
    operation()
    samples = []
    for _ in range(repeat_count):
        start = perf_counter()
        result = operation()
        samples.append((perf_counter() - start) * 1000)
    q25, q75 = np.percentile(samples, [25, 75])
    return result, {
        "runtime_median_ms": float(np.median(samples)),
        "runtime_spread_ms": float(q75 - q25),
        "runtime_samples_ms": samples,
        "repeat_count": repeat_count,
        "warmup_count": 1,
    }


def output_peak_background_ratio(edges, grad_dir, lines, delta_deg=10.0):
    """Compare FINAL output lines on identical diagnostic voting windows.

    Each window covers +/-5 px and +/-2 deg, sampled at 0.5 px / 0.25 deg.
    All methods use every eligible input edge, outside the timed detection.
    This common local validation metric is separate from native accumulators.
    """
    from hough import hough_accumulate

    windows, peaks, backgrounds = [], [], []
    step_theta = np.deg2rad(0.25)
    radius_theta = np.deg2rad(2.0)
    for rho, theta in _lines_array(lines):
        A, thetas, rhos = hough_accumulate(
            edges,
            (theta - radius_theta, theta + radius_theta + step_theta),
            (rho - 5.0, rho + 5.0),
            17,
            21,
            grad_dir,
            delta_deg if grad_dir is not None else None,
        )
        measured = peak_background_ratio(
            A, rhos, thetas, [(rho, theta)], rho_radius_px=1.0, theta_radius_deg=0.5
        )
        peaks.append(measured["peak_mean"])
        backgrounds.append(measured["background_mean"])
        windows.append(
            {
                "A": A,
                "rhos": rhos,
                "thetas": thetas,
                "rho": float(rho),
                "theta": float(theta),
            }
        )
    peak = float(np.mean(peaks)) if peaks else None
    background = float(np.mean(backgrounds)) if backgrounds else None
    ratio = None
    if peak is not None and background is not None:
        if background > 0:
            ratio = peak / background
        elif peak > 0:
            ratio = float("inf")
    return {
        "peak_background_ratio": ratio,
        "peak_mean": peak,
        "background_mean": background,
        "windows": windows,
        "stage": "output_common_local",
    }


def plot_accumulator(ax, A, rhos, thetas, *, vmax, title):
    """Use returned physical bin centers, raw votes and an explicit shared vmax."""
    A, rhos, thetas = np.asarray(A), np.asarray(rhos), np.asarray(thetas)
    if (
        A.shape != (len(rhos), len(thetas))
        or len(rhos) < 2
        or len(thetas) < 2
        or not np.all(np.diff(rhos) > 0)
        or not np.all(np.diff(thetas) > 0)
        or not np.all(np.isfinite(A))
        or not np.all(np.isfinite(rhos))
        or not np.all(np.isfinite(thetas))
        or np.any(A < 0)
        or not np.isfinite(vmax)
        or vmax <= 0
    ):
        raise ValueError(
            "Need finite accumulator, ascending physical centers and positive common vmax"
        )
    artist = ax.pcolormesh(
        np.rad2deg(thetas),
        rhos,
        A,
        shading="nearest",
        vmin=0,
        vmax=vmax,
        cmap="viridis",
    )
    ax.set(xlabel="Theta normal (deg)", ylabel="Rho (px)", title=title)
    return artist


def plot_lines(ax, image, predicted, truth=(), *, title):
    """Overlay supplied lines only; does not detect or refine any lines."""
    height, width = image.shape
    ax.imshow(image, cmap="gray", vmin=0, vmax=255)
    for values, color, style, label in (
        (truth, "lime", "--", "Ground truth"),
        (predicted, "red", "-", "Detected"),
    ):
        for k, (rho, theta) in enumerate(_lines_array(values)):
            cosine, sine = np.cos(theta), np.sin(theta)
            if abs(sine) > abs(cosine):
                x = np.array([0, width - 1])
                y = (rho - x * cosine) / sine
            else:
                y = np.array([0, height - 1])
                x = (rho - y * sine) / cosine
            ax.plot(x, y, color=color, linestyle=style, label=label if k == 0 else None)
    ax.set(
        xlim=(-0.5, width - 0.5),
        ylim=(height - 0.5, -0.5),
        xlabel="x (px)",
        ylabel="y (px)",
        title=title,
    )
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(handles, labels, loc="upper right")


def proposed_plan(image_ids):
    """Generate E1-E4 configurations; the runner records actual grid dimensions."""
    rows = []
    for image_id in image_ids:
        for step in (0.25, 0.5, 1.0, 2.0):
            rows.append(
                {
                    "experiment_id": "E1_theta",
                    "image_id": image_id,
                    "method": "standard",
                    "requested_delta_theta_deg": step,
                    "requested_delta_rho_px": 1.0,
                }
            )
        for step in (0.5, 1.0, 2.0, 4.0):
            rows.append(
                {
                    "experiment_id": "E1_rho",
                    "image_id": image_id,
                    "method": "standard",
                    "requested_delta_theta_deg": 1.0,
                    "requested_delta_rho_px": step,
                }
            )
        for levels in (1, 2, 3):
            for factor in (2, 4, 8):
                rows.append(
                    {
                        "experiment_id": "E2",
                        "image_id": image_id,
                        "method": "multiscale",
                        "requested_delta_theta_deg": 1.0,
                        "requested_delta_rho_px": 2.0,
                        "n_levels": levels,
                        "refine_factor": factor,
                    }
                )
        for method, theta, rho in (
            ("coarse", 1.0, 2.0),
            ("fine", 0.25, 0.5),
            ("multiscale", 1.0, 2.0),
        ):
            row = {
                "experiment_id": "E3",
                "image_id": image_id,
                "method": method,
                "requested_delta_theta_deg": theta,
                "requested_delta_rho_px": rho,
            }
            if method == "multiscale":
                row.update(n_levels=2, refine_factor=8)
            rows.append(row)
        for use_gradient in (False, True):
            rows.append(
                {
                    "experiment_id": "E4",
                    "image_id": image_id,
                    "method": "standard",
                    "requested_delta_theta_deg": 1.0,
                    "requested_delta_rho_px": 1.0,
                    "use_gradient": use_gradient,
                    "delta_deg": 10 if use_gradient else None,
                }
            )
    for i, row in enumerate(rows):
        row.update(
            config_id=f"hough_{i + 1:04d}",
            status="planned",
            repeat_count=5,
            warmup_count=1,
            gradient_source="AI_written_NumPy_Canny_Sobel_sigma1_percentile85_low0.4"
            if row["image_id"] == "hough_real"
            else "ideal_line_normals_with_random_outlier_directions",
            nms_radius=3,
            smooth_sigma=1.0,
        )
        if row["experiment_id"] != "E4":
            row["use_gradient"] = False
        if row["experiment_id"] in ("E2", "E3"):
            row["use_gradient"] = True
            row["delta_deg"] = 10
        if not row["use_gradient"]:
            row["gradient_source"] = "unused"
    return rows


METRIC_COLUMNS = [
    "config_id",
    "experiment_id",
    "image_id",
    "method",
    "delta_theta_deg",
    "delta_rho_px",
    "n_theta",
    "n_rho",
    "n_levels",
    "refine_factor",
    "use_gradient",
    "delta_deg",
    "gradient_source",
    "nms_radius",
    "smooth_sigma",
    "gt_count",
    "matched_count",
    "missed_count",
    "false_count",
    "angle_error_deg",
    "peak_background_ratio",
    "accumulator_stage",
    "runtime_median_ms",
    "runtime_spread_ms",
    "repeat_count",
    "runtime_samples_ms",
    "status",
]
