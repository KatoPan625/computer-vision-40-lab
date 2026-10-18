"""AI-assisted experiment for PDF 3.4; not student-authored coursework.

Only smoothing changes between the two NumPy Canny runs. Required B2
algorithms remain in integral_image.py/adaptive_threshold.py. NMS/hysteresis
logic reuses the group's AI-written C3 canny_edges, copied for independence.
"""

import json
import platform
from collections import deque
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .baseline import local_mean_integral
from .convolve2d_numpy import convolve2d


def box_widths(sigma):
    """Three odd widths near the ideal sqrt(4*sigma**2+1).

    A normalized odd box of width w has variance (w*w-1)/12 per axis;
    independent convolution variances add. Choose the nearest variance
    using the adjacent odd widths, and report the resulting sigma_eff.
    """
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("sigma must be positive and finite")
    lower = max(1, int(np.floor(np.sqrt(4 * sigma * sigma + 1))))
    if lower % 2 == 0:
        lower -= 1
    upper = lower + 2
    count = min(
        range(4),
        key=lambda n: abs(
            (n * (lower * lower - 1) + (3 - n) * (upper * upper - 1)) / 12
            - sigma * sigma
        ),
    )
    return (lower,) * count + (upper,) * (3 - count)


def gaussian_kernel(sigma):
    """Sample exp(-x²/(2 sigma²)), truncate at ceil(4 sigma), normalize."""
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("sigma must be positive and finite")
    radius = int(np.ceil(4 * sigma))
    x = np.arange(-radius, radius + 1, dtype=float)
    kernel = np.exp(-x * x / (2 * sigma * sigma))
    return kernel / kernel.sum()


def smooth_gaussian(image, sigma):
    kernel = gaussian_kernel(sigma)
    radius = len(kernel) // 2
    padded = np.pad(np.asarray(image, dtype=float), radius, mode="reflect")
    result = convolve2d(convolve2d(padded, kernel[None, :]), kernel[:, None])
    return result[radius:-radius, radius:-radius]


def smooth_three_boxes(image, widths):
    radius = sum((w - 1) // 2 for w in widths)
    result = np.pad(np.asarray(image, dtype=float), radius, mode="reflect")
    for width in widths:
        result = local_mean_integral(result, (width - 1) // 2)
    return result[radius:-radius, radius:-radius] if radius else result


def canny_from_smoothed(image):
    """Same Sobel, L2 magnitude, NMS and hysteresis after either smoother.

    Reuses C3's AI-written four-direction NMS and queue hysteresis locally;
    fixed thresholds 20/50 replace its percentile thresholds for this test.
    """
    image = np.asarray(image, dtype=float)
    if image.ndim != 2 or min(image.shape) < 3 or not np.isfinite(image).all():
        raise ValueError("a finite grayscale image at least 3x3 is required")
    if image.min() < -1e-9 or image.max() > 255 + 1e-9:
        raise ValueError("Canny experiment expects intensities in [0,255]")
    image = np.clip(image, 0, 255)
    sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=float)
    padded = np.pad(image, 1, mode="reflect")
    gx = convolve2d(padded, sobel_x)[1:-1, 1:-1]
    gy = convolve2d(padded, sobel_x.T)[1:-1, 1:-1]
    magnitude = np.hypot(gx, gy)
    sector = ((np.rad2deg(np.arctan2(gy, gx) % np.pi) + 22.5) // 45).astype(int) % 4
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
    weak, edges = thin >= 20, thin >= 50
    queue = deque(zip(*np.nonzero(edges)))
    while queue:
        y, x = queue.popleft()
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                yy, xx = y + dy, x + dx
                if 0 <= yy < h and 0 <= xx < w and weak[yy, xx] and not edges[yy, xx]:
                    edges[yy, xx] = True
                    queue.append((yy, xx))
    return edges


def edge_metrics(edges, gt_points, lines, margin, tolerance=1.0):
    """Interior precision against exact lines and recall of sampled GT points.

    lines contain normalized (a_y,a_x,rho), so |a_y*y+a_x*x-rho|
    is distance in pixels. GT-to-detection uses Euclidean distance. Empty
    detections give recall=0 and NaN localization, never a perfect error.
    """
    interior = np.asarray(edges, dtype=bool).copy()
    interior[:margin] = interior[-margin:] = False
    interior[:, :margin] = interior[:, -margin:] = False
    detected = np.column_stack(np.nonzero(interior))
    gt_points = np.asarray(gt_points, dtype=float)
    if len(detected):
        lines = np.asarray(lines, dtype=float)
        distances = np.abs(detected @ lines[:, :2].T - lines[:, 2]).min(axis=1)
        nearest = np.concatenate(
            [
                np.sqrt(
                    ((gt_points[start : start + 128, None, :] - detected) ** 2).sum(
                        axis=2
                    )
                ).min(axis=1)
                for start in range(0, len(gt_points), 128)
            ]
        )
        mean_distance = float(distances.mean())
        p95 = float(np.percentile(distances, 95))
        gt_mean = float(nearest.mean())
        precision = float(np.mean(distances <= tolerance))
        matched = int(np.sum(nearest <= tolerance))
    else:
        mean_distance = p95 = gt_mean = float("nan")
        precision = 0.0
        matched = 0
    return {
        "detected_pixels": len(detected),
        "gt_points": len(gt_points),
        "matched_gt_points": matched,
        "missed_gt_points": len(gt_points) - matched,
        "recall_1px": matched / len(gt_points),
        "precision_1px": precision,
        "mean_detected_gt_distance_px": mean_distance,
        "p95_detected_gt_distance_px": p95,
        "mean_gt_detected_distance_px": gt_mean,
    }


def synthetic_scenes(seed=20261018):
    """Three known interior edges: isolated, slanted and a 12px stripe.

    A 4x4 subpixel grid per pixel samples the ideal mathematical step.
    Add the same seeded Gaussian sensor noise (std=6) before both smoothers.
    GT remains the continuous edge, not a threshold of a noisy observation.
    """
    shape = (192, 256)
    margin = 40
    y, x = np.indices(shape, dtype=float)
    rng = np.random.default_rng(seed)
    angle = np.deg2rad(25)
    definitions = [
        ("isolated_step", [(0.0, 1.0, 127.35)]),
        (
            "slanted_step",
            [
                (
                    np.sin(angle),
                    np.cos(angle),
                    95.5 * np.sin(angle) + 127.35 * np.cos(angle),
                )
            ],
        ),
        ("narrow_stripe", [(0.0, 1.0, 121.35), (0.0, 1.0, 133.35)]),
    ]
    scenes = []
    offsets = (np.arange(4) + 0.5) / 4 - 0.5
    for name, lines in definitions:
        coverage = np.zeros(shape)
        for oy in offsets:
            for ox in offsets:
                signed = [ay * (y + oy) + ax * (x + ox) - rho for ay, ax, rho in lines]
                foreground = signed[0] >= 0
                if len(lines) == 2:
                    foreground &= signed[1] <= 0
                coverage += foreground / 16
        clean = 40 + 160 * coverage
        image = np.clip(clean + rng.normal(0, 6, shape), 0, 255)
        points = []
        for ay, ax, rho in lines:
            yy = np.arange(margin, shape[0] - margin)
            xx = (rho - ay * yy) / ax
            valid = (xx >= margin) & (xx < shape[1] - margin)
            points.extend(zip(yy[valid], xx[valid]))
        scenes.append((name, image, np.asarray(points), lines))
    return scenes, margin


def run_experiment(output_dir):
    """Write measured CSV/PNG/Markdown; called from the B2 notebook."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    sigmas = [0.7, 1.0, 1.4, 2.0, 3.0, 4.0, 6.0, 8.0]
    scenes, margin = synthetic_scenes()
    kernel_rows, image_rows, edge_rows = [], [], []
    examples = {}
    fig, axes = plt.subplots(2, 4, figsize=(14, 6))
    for sigma, ax in zip(sigmas, axes.flat):
        widths = box_widths(sigma)
        box_kernel = np.array([1.0])
        for width in widths:
            box_kernel = np.convolve(box_kernel, np.ones(width) / width)
        gaussian = gaussian_kernel(sigma)
        support = max(len(box_kernel), len(gaussian))
        box_kernel = np.pad(box_kernel, (support - len(box_kernel)) // 2)
        gaussian = np.pad(gaussian, (support - len(gaussian)) // 2)
        positions = np.arange(support) - support // 2
        sigma_eff = float(np.sqrt(sum((w * w - 1) / 12 for w in widths)))
        kernel_rows.append(
            {
                "sigma": sigma,
                "widths": str(widths),
                "sigma_eff": sigma_eff,
                "kernel_l1": float(np.abs(box_kernel - gaussian).sum()),
                "kernel_rmse": float(np.sqrt(np.mean((box_kernel - gaussian) ** 2))),
                "kernel_relative_l2": float(
                    np.linalg.norm(box_kernel - gaussian) / np.linalg.norm(gaussian)
                ),
            }
        )
        ax.plot(positions, gaussian, label="Gaussian")
        ax.plot(positions, box_kernel, "--", label="3 boxes")
        ax.set_title(f"sigma={sigma:g}, widths={widths}")
        ax.grid(alpha=0.2)
        for name, image, points, lines in scenes:
            smoothed = {
                "Gaussian": smooth_gaussian(image, sigma),
                "Three boxes": smooth_three_boxes(image, widths),
            }
            difference = (smoothed["Three boxes"] - smoothed["Gaussian"])[
                margin:-margin, margin:-margin
            ]
            image_rows.append(
                {
                    "sigma": sigma,
                    "scene": name,
                    "image_rmse_graylevels": float(np.sqrt(np.mean(difference**2))),
                    "image_max_abs_graylevels": float(np.max(np.abs(difference))),
                }
            )
            edges = {}
            for method, result in smoothed.items():
                edges[method] = canny_from_smoothed(result)
                edge_rows.append(
                    {
                        "sigma": sigma,
                        "scene": name,
                        "method": method,
                        **edge_metrics(edges[method], points, lines, margin),
                    }
                )
            if sigma in (1.0, 3.0, 8.0) and name in ("slanted_step", "narrow_stripe"):
                examples[name, sigma] = (image, edges, points)
    axes[0, 0].legend()
    fig.suptitle("1D kernel comparison (2D filters are separable)")
    fig.tight_layout()
    fig.savefig(output_dir / "box_gaussian_kernels.png", dpi=140)
    plt.show()
    kernels = pd.DataFrame(kernel_rows)
    images = pd.DataFrame(image_rows)
    metrics = pd.DataFrame(edge_rows)
    kernels.to_csv(output_dir / "box_gaussian_kernel_metrics.csv", index=False)
    images.to_csv(output_dir / "box_gaussian_image_metrics.csv", index=False)
    metrics.to_csv(output_dir / "box_gaussian_canny_metrics.csv", index=False)
    comparison = metrics[metrics.method == "Gaussian"].merge(
        metrics[metrics.method == "Three boxes"],
        on=["sigma", "scene"],
        suffixes=("_gaussian", "_boxes"),
    )
    comparison["localization_delta_px"] = (
        comparison.mean_gt_detected_distance_px_boxes
        - comparison.mean_gt_detected_distance_px_gaussian
    )
    comparison["recall_delta"] = (
        comparison.recall_1px_boxes - comparison.recall_1px_gaussian
    )
    comparison["within_practical_tolerance"] = (
        (comparison.localization_delta_px.abs() <= 0.25)
        & (comparison.recall_delta.abs() <= 0.02)
        & (comparison.recall_1px_boxes >= 0.95)
        & (comparison.recall_1px_gaussian >= 0.95)
        & (comparison.precision_1px_boxes >= 0.95)
        & (comparison.precision_1px_gaussian >= 0.95)
    )
    comparison.to_csv(output_dir / "box_gaussian_canny_comparison.csv", index=False)
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for column, (name, _, _, _) in enumerate(scenes):
        for method, style in [("Gaussian", "o-"), ("Three boxes", "s--")]:
            rows = metrics[(metrics.scene == name) & (metrics.method == method)]
            axes[0, column].plot(
                rows.sigma, rows.mean_gt_detected_distance_px, style, label=method
            )
            axes[1, column].plot(rows.sigma, rows.recall_1px, style, label=method)
        axes[0, column].set(title=name, ylabel="GT to detected mean distance (px)")
        axes[1, column].set(
            xlabel="sigma (pixels)", ylabel="GT recall within 1 pixel", ylim=(0, 1.03)
        )
        for row in range(2):
            axes[row, column].grid(alpha=0.25)
    axes[0, 0].legend()
    fig.tight_layout()
    fig.savefig(output_dir / "box_gaussian_canny_curves.png", dpi=140)
    plt.show()
    fig, axes = plt.subplots(len(examples), 3, figsize=(12, 15))
    for row, ((name, sigma), (image, edges, points)) in enumerate(examples.items()):
        for column, (method, shown) in enumerate(
            [("Noisy input", image), *edges.items()]
        ):
            axes[row, column].imshow(
                shown, cmap="gray", vmin=0, vmax=255 if column == 0 else 1
            )
            axes[row, column].plot(
                points[:, 1], points[:, 0], ".", color="red", markersize=0.5
            )
            axes[row, column].set(
                xlim=(90, 165),
                ylim=(145, 45),
                title=f"{name}, sigma={sigma:g}: {method}",
            )
            axes[row, column].axis("off")
    fig.suptitle("Interior crop; red = continuous GT samples, same Canny thresholds")
    fig.tight_layout()
    fig.savefig(output_dir / "box_gaussian_canny_examples.png", dpi=140)
    plt.show()
    accepted = comparison.groupby("sigma").within_practical_tolerance.all()
    accepted_sigmas = [float(s) for s, accepted_all in accepted.items() if accepted_all]
    metadata = {
        "seed": 20261018,
        "shape": [192, 256],
        "noise_std": 6,
        "supersampling": 4,
        "sigmas": sigmas,
        "evaluation_margin_px": margin,
        "gt_matching_tolerance_px": 1,
        "practical_delta_localization_px": 0.25,
        "practical_delta_recall": 0.02,
        "minimum_recall_precision": 0.95,
        "accepted_all_scenes_sigmas": accepted_sigmas,
        "canny": {
            "implementation": "NumPy; local copy of C3 AI-written NMS4/hysteresis logic",
            "derivatives": "own convolve2d Sobel, float64, reflect padding",
            "low": 20,
            "high": 50,
            "L2gradient": True,
        },
        "padding": "reflect before smoothing; evaluate only interior",
        "gaussian": "sampled exp(-x*x/(2*sigma*sigma)), normalized, truncate ceil(4*sigma)",
        "boxes": "three integral-image means; adjacent odd widths minimize variance mismatch",
        "provenance": "synthetic analytic steps/12px stripe; AI-assisted; user has not edited",
        "scenes": [
            {"name": name, "lines_yxrho": lines, "gt_sample_count": len(points)}
            for name, image, points, lines in scenes
        ],
        "python": platform.python_version(),
        "numpy": np.__version__,
        "sources": [
            "Computer_Vision 40.pdf, section 3.4 pages 7-8",
            "Group B3 hough.py canny_edges: AI-written NMS/hysteresis logic copied locally; fixed thresholds here",
        ],
    }
    (output_dir / "box_gaussian_environment.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    analysis = "# Ba box filter, Gaussian và Canny — câu hỏi 3.4\n\n"
    analysis += (
        "Ba box 2D được tính bằng ảnh tích phân, dùng cùng ba bề rộng ở hai trục. "
        "Phương sai mỗi box là (w²−1)/12; chọn hai bề rộng lẻ kề nhau để tổng gần sigma². "
        "sigma_eff có thể khác sigma vì lượng tử hóa bề rộng, đặc biệt khi sigma nhỏ. "
        "Gaussian tham chiếu là kernel giải tích lấy mẫu, cắt tại ceil(4 sigma), chuẩn hóa; không coi ba box là Gaussian chính xác.\n\n"
        "Seed 20261018, 3 ảnh 192×256: bậc thang đứng, bậc thang nghiêng 25°, dải sáng rộng 12 px; "
        "lấy mẫu 4×4 và thêm nhiễu Gaussian std=6. GT là đường biên liên tục của hình lý tưởng. "
        "Loại viền 40 px khỏi phép đo để padding không tạo lợi thế. Cả hai nhánh dùng cùng Sobel tự tính, "
        "float64, NMS 4 hướng/hysteresis NumPy, ngưỡng 20/50 và L2; chỉ bước làm mượt khác nhau. "
        "Logic NMS/hysteresis dùng lại từ canny_edges của nhóm ở Bài 3, có nguồn AI, "
        "sao chép cục bộ để Bài 2 chạy độc lập; không gọi Canny thư viện.\n\n"
    )
    analysis += (
        "Phép đo kernel là L1/RMSE/relativeL2 của kernel1D đã căn tâm; kernel2D là tích ngoài. "
        "Image RMSE/maxabs đo giá trị xám trong nội thất. Khoảng cách GT→detection và detection→GT "
        "được báo riêng với recall/precision trong 1 px; không coi việc bỏ mất biên là sai số 0. "
        "CSV comparison ghi chênh lệch định vị và recall (box−Gaussian) cho từng sigma/ảnh.\n\n"
    )
    analysis += f"Các sigma đã thử đạt đồng thời mọi ảnh theo tiêu chí thực dụng: **{accepted_sigmas}**. "
    analysis += (
        "Tiêu chí đặt trước: |chênh mean GT→detection|≤0.25px, |chênh recall|≤0.02, "
        "và cả precision/recall của hai nhánh ≥0.95. Đây là ngưỡng thực dụng cho bộ ảnh này, "
        "không phải kiểm định ý nghĩa thống kê hoặc một mốc sigma phổ quát. "
        "Khi sigma lớn so với dải 12 px, biên gần nhau bị dịch hoặc mất; cần đọc recall cùng sai số. "
        "Không kết luận “từ một sigma nào trở lên luôn không có khác biệt”.\n\n"
    )
    analysis += (
        "Bảng tóm tắt đo được (mean trên 3 ảnh, không dùng thay bảng từng ảnh). "
        "Nếu bất kỳ ảnh nào không có biên phát hiện, chênh định vị tổng hợp là NaN "
        "(không xác định), không bỏ ảnh thiếu rồi báo trung bình của các ảnh còn lại.\n\n"
    )
    analysis += "| sigma | kernel relativeL2 | image RMSE | delta mean GT→edge (px) | min recall Gaussian | min recall boxes |\n|---:|---:|---:|---:|---:|---:|\n"
    for sigma in sigmas:
        c = comparison[comparison.sigma == sigma]
        delta = c.localization_delta_px.mean(skipna=False)
        delta_text = f"{delta:+.4f}" if np.isfinite(delta) else "NaN"
        analysis += f"| {sigma:g} | {kernels[kernels.sigma == sigma].kernel_relative_l2.iloc[0]:.4f} | {images[images.sigma == sigma].image_rmse_graylevels.mean():.4f} | {delta_text} | {c.recall_1px_gaussian.min():.4f} | {c.recall_1px_boxes.min():.4f} |\n"
    analysis += "\nNguồn: PDF 3.4 trang 7–8; logic NMS/hysteresis từ canny_edges của nhóm ở Bài 3 (AI-written), sao chép cục bộ; ngưỡng cố định được đặt riêng cho phép so sánh này. Mã/thiết kế thí nghiệm có AI hỗ trợ; người dùng xác nhận chưa chỉnh sửa.\n"
    (output_dir / "box_gaussian_analysis.md").write_text(analysis, encoding="utf-8")
    print(analysis)
    assert len(kernels) == 8 and len(images) == 24 and len(metrics) == 48
    assert np.isfinite(images.image_rmse_graylevels).all()
    return kernels, images, metrics, comparison
