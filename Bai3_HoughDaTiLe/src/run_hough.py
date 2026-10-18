"""Run all planned Hough configurations and export measured results and figures."""

import csv
import json
import platform
import sys
from importlib.metadata import version
from pathlib import Path

import matplotlib

if __name__ == "__main__":
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from hough import canny_edges, find_peaks, hough_accumulate, hough_multiscale
from hough_experiments import (
    METRIC_COLUMNS,
    benchmark,
    match_lines,
    output_peak_background_ratio,
    peak_background_ratio,
    plot_accumulator,
    plot_lines,
    proposed_plan,
)


def load_cases(root):
    data = root / "data"
    manifest = json.loads((data / "hough_manifest.json").read_text(encoding="utf-8"))
    cases = []
    for entry in manifest["synthetic"]:
        with np.load(data / entry["edge_file"], allow_pickle=False) as arrays:
            edges, gradient = arrays["edges"].copy(), arrays["grad_dir"].copy()
        cases.append(
            {
                "id": entry["image_id"],
                "image": np.array(Image.open(data / entry["image_file"])),
                "edges": edges,
                "gradient": gradient,
                "gradient_source": entry["gradient_source"],
                "truth": [
                    (p["rho_px"], np.deg2rad(p["theta_deg"])) for p in entry["lines"]
                ],
            }
        )
    image = np.array(Image.open(data / "hough_real.png"))
    edges, gradient = canny_edges(image, sigma=1, low_ratio=0.4, high_percentile=85)
    np.savez_compressed(data / "hough_real.npz", edges=edges, grad_dir=gradient)
    manifest["real"].update(
        edge_file="hough_real.npz",
        edge_source="AI_written_NumPy_Canny_sigma1_percentile85_low0.4",
        gradient_source="NumPy_Sobel_modulo_pi",
        edge_count=int(edges.sum()),
        preprocessing={"sigma": 1.0, "low_ratio": 0.4, "high_percentile": 85},
        status="ready",
    )
    (data / "hough_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    cases.append(
        {
            "id": "hough_real",
            "image": image,
            "edges": edges,
            "gradient": gradient,
            "gradient_source": "AI_written_NumPy_Canny_Sobel_sigma1_percentile85_low0.4",
            "truth": None,
        }
    )
    return cases


def _operation(case, config):
    edges = case["edges"]
    gradient = case["gradient"] if config["use_gradient"] else None
    step_theta = config["requested_delta_theta_deg"]
    step_rho = config["requested_delta_rho_px"]
    if config["method"] == "multiscale":
        return lambda: hough_multiscale(
            edges,
            gradient,
            n_levels=config["n_levels"],
            refine_factor=config["refine_factor"],
            n_peaks=8,
            delta_theta_deg=step_theta,
            delta_rho_px=step_rho,
            delta_deg=10,
            nms_radius=3,
            smooth_sigma=1,
            return_diagnostics=True,
        )
    D = float(np.ceil(np.hypot(*edges.shape)))
    half_bins = int(np.ceil(D / step_rho))
    extent = (half_bins - 0.5) * step_rho
    count_theta = int(np.ceil(180 / step_theta))

    def standard():
        A, thetas, rhos = hough_accumulate(
            edges,
            (0, np.pi),
            (-extent, extent),
            count_theta,
            2 * half_bins,
            gradient,
            10 if gradient is not None else None,
        )
        peaks = find_peaks(A, 8, 3, 1)
        lines = [(rho, theta) for rho, theta, _ in peaks]
        return lines, {
            "A": A,
            "thetas": thetas,
            "rhos": rhos,
            "coarse_peaks": peaks,
            "stage": "standard_global",
            "refinements": [],
        }

    return standard


def _save_comparison(root, case, group, outputs):
    fig, axes = plt.subplots(
        len(outputs), 2, figsize=(12, 3.6 * len(outputs)), squeeze=False
    )
    vmax = max(float(item["diagnostics"]["A"].max()) for item in outputs)
    vmax = max(vmax, 1)
    for (ax_a, ax_image), item in zip(axes, outputs):
        row, diag = item["row"], item["diagnostics"]
        title = (
            f"{row['method']}: dtheta={row['delta_theta_deg']:.3g} deg, "
            f"drho={row['delta_rho_px']:.3g} px"
        )
        if group == "E4":
            title += f"; gradient={row['use_gradient']}"
        artist = plot_accumulator(
            ax_a,
            diag["A"],
            diag["rhos"],
            diag["thetas"],
            vmax=vmax,
            title=title + "\n" + diag["stage"],
        )
        fig.colorbar(artist, ax=ax_a, label="Raw votes")
        plot_lines(
            ax_image, case["image"], item["lines"], case["truth"] or (), title=title
        )
    fig.suptitle(f"{group} - {case['id']} | green: GT, red: detected", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    name = f"hough_{case['id']}_{group}.png"
    fig.savefig(root / "results" / name, dpi=130)
    plt.close(fig)
    return name


def _save_levels(root, case, rows):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for factor in (2, 4, 8):
        selected = sorted(
            (r for r in rows if r["refine_factor"] == factor),
            key=lambda r: r["n_levels"],
        )
        levels = [r["n_levels"] for r in selected]
        if case["truth"] is not None:
            errors = [
                np.nan if r["angle_error_deg"] is None else r["angle_error_deg"]
                for r in selected
            ]
            axes[0].plot(levels, errors, "o-", label=f"r={factor}")
            axes[2].plot(
                levels, [r["missed_count"] for r in selected], "o-", label=f"r={factor}"
            )
        axes[1].plot(
            levels,
            [r["runtime_median_ms"] for r in selected],
            "o-",
            label=f"r={factor}",
        )
    for ax, ylabel in zip(
        axes,
        ["Mean matched angle error (deg)", "Runtime median (ms)", "Missed GT lines"],
    ):
        ax.set(xlabel="n_levels (including coarse)", ylabel=ylabel, xticks=[1, 2, 3])
        ax.grid(alpha=0.3)
        handles, _ = ax.get_legend_handles_labels()
        if handles:
            ax.legend()
    if case["truth"] is None:
        for ax in (axes[0], axes[2]):
            ax.text(
                0.5,
                0.5,
                "No ground truth\nmetric not available",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )
    fig.suptitle(f"E2 - {case['id']}; error excludes misses, reported separately")
    fig.tight_layout()
    name = f"hough_{case['id']}_E2.png"
    fig.savefig(root / "results" / name, dpi=130)
    plt.close(fig)
    return name


def _save_diagnostics(root, case, diag, method):
    arrays = {
        "coarse_A": diag["A"],
        "coarse_rhos": diag["rhos"],
        "coarse_thetas": diag["thetas"],
    }
    for i, local in enumerate(diag["refinements"]):
        for key in (
            "A",
            "rhos",
            "thetas",
            "origin_xy",
            "voter_indices",
            "parent_rho",
            "parent_theta",
            "parent_dr",
            "parent_dt",
            "candidate",
            "level",
            "point_count",
            "rho",
            "theta",
        ):
            arrays[f"local_{i}_{key}"] = local[key]
    for i, window in enumerate(diag["output_windows"]):
        for key in ("A", "rhos", "thetas", "rho", "theta"):
            arrays[f"output_{i}_{key}"] = window[key]
    np.savez_compressed(
        root / "results" / f"hough_{case['id']}_{method}_diagnostics.npz", **arrays
    )
    if diag["refinements"]:
        local = diag["refinements"][0]
        fig, ax = plt.subplots(figsize=(7, 5))
        artist = plot_accumulator(
            ax,
            local["A"],
            local["rhos"],
            local["thetas"],
            vmax=max(1, local["A"].max()),
            title=f"{case['id']} | candidate {local['candidate']}, level {local['level']}",
        )
        ax.set_ylabel("Global rho (px), top-left image origin")
        fig.colorbar(artist, ax=ax, label="Raw local votes")
        fig.tight_layout()
        fig.savefig(root / "results" / f"hough_{case['id']}_refinement.png", dpi=130)
        plt.close(fig)


def _save_output_windows(root, case, outputs):
    fig, axes = plt.subplots(1, len(outputs), figsize=(15, 4.5), squeeze=False)
    available = [item["diagnostics"]["output_windows"] for item in outputs]
    vmax = max(
        (float(windows[0]["A"].max()) for windows in available if windows), default=1
    )
    for ax, item, windows in zip(axes[0], outputs, available):
        if not windows:
            ax.text(
                0.5,
                0.5,
                "No detected lines",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )
            continue
        window = windows[0]
        artist = plot_accumulator(
            ax,
            window["A"],
            window["rhos"],
            window["thetas"],
            vmax=max(1, vmax),
            title=item["row"]["method"] + " - output line 0",
        )
        fig.colorbar(artist, ax=ax, label="All eligible input edge votes")
    fig.suptitle(
        f"E3 output validation - {case['id']} | identical 21x17 diagnostic windows"
    )
    fig.tight_layout()
    name = f"hough_{case['id']}_E3_output_quality.png"
    fig.savefig(root / "results" / name, dpi=130)
    plt.close(fig)
    return name


def write_report(root, records):
    def number(value, digits=3):
        if value is None:
            return "—"
        return f"{value:.{digits}f}"

    lines = [
        "# Kết quả Hough đa tỉ lệ — An",
        "",
        (
            f"Đã chạy {len(records)} cấu hình trên 5 ảnh tổng hợp và 1 ảnh Sudoku thật. "
            "Mỗi cấu hình có 1 lượt khởi động và 5 lượt đo. Đây là số liệu đo trực tiếp; "
            "phần cài đặt và thí nghiệm đều do AI hỗ trợ theo chỉ dẫn mới của người dùng."
            " E1 tắt gradient; E2/E3 bật gradient delta=10° cho mọi phương pháp; "
            "E4 so sánh tắt/bật gradient trên cùng edges."
        ),
        "",
        "## E3: Hough thô, mịn và đa tỉ lệ",
        "",
        "| Ảnh | Phương pháp | Đúng/GT | Bỏ sót | Thừa | Sai số góc (độ) | Đỉnh/nền | Tầng đo | Thời gian (ms) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in records:
        if r["experiment_id"] == "E3":
            count = (
                "Không có GT"
                if r["gt_count"] is None
                else f"{r['matched_count']}/{r['gt_count']}"
            )
            lines.append(
                f"| {r['image_id']} | {r['method']} | {count} | "
                f"{number(r['missed_count'], 0)} | {number(r['false_count'], 0)} | "
                f"{number(r['angle_error_deg'])} | {number(r['peak_background_ratio'], 1)} | "
                f"{r['accumulator_stage']} | {number(r['runtime_median_ms'], 2)} |"
            )
    lines += [
        "",
        "### A thực của thuật toán: dữ liệu chẩn đoán riêng",
        "",
        (
            "Bảng chính ở trên dùng vùng đánh giá chung tại các đường đầu ra cuối. "
            "Bảng dưới dùng A thực sự sinh trong thuật toán. Với đa tỉ lệ, lấy A ở "
            "tầng cuối của từng ứng viên, không dùng A thô thay thế. Các miền nền native "
            "khác nhau nên không dùng riêng bảng này để xếp hạng ba phương pháp."
        ),
        "",
        "| Ảnh | Phương pháp | Đỉnh/nền native | Tầng native |",
        "|---|---|---|---|",
    ]
    for r in records:
        if r["experiment_id"] == "E3":
            lines.append(
                f"| {r['image_id']} | {r['method']} | {number(r['native_peak_background_ratio'], 2)} | {r['native_accumulator_stage']} |"
            )
    oblique = {
        r["method"]: r
        for r in records
        if r["image_id"] == "hough_mixed_oblique" and r["experiment_id"] == "E3"
    }
    lines += [
        "",
        (
            f"Ảnh bổ sung có góc pháp tuyến 35,37° và 110,63°, không khớp lưới thô 1°. "
            f"Sai số góc trung bình đã ghép: thô {number(oblique['coarse']['angle_error_deg'])}°, "
            f"mịn {number(oblique['fine']['angle_error_deg'])}°, đa tỉ lệ {number(oblique['multiscale']['angle_error_deg'])}°. "
            "Các đường thừa/bỏ sót vẫn được báo ở bảng; không đổi GT để ép phương pháp nào thắng."
        ),
        "",
    ]
    example = {
        r["method"]: r
        for r in records
        if r["image_id"] == "hough_long_short" and r["experiment_id"] == "E3"
    }
    coarse, fine, multi = (example[k] for k in ("coarse", "fine", "multiscale"))
    lines += [
        "",
        (
            f"Trên ảnh dài/ngắn sạch: Hough thô ghép được {coarse['matched_count']}/2 đường; "
            f"Hough mịn {fine['matched_count']}/2; đa tỉ lệ {multi['matched_count']}/2. "
            f"Đa tỉ lệ mất {multi['runtime_median_ms']:.2f} ms, so với "
            f"{fine['runtime_median_ms']:.2f} ms của lưới mịn toàn miền "
            f"(tỉ số thời gian mịn/đa tỉ lệ {fine['runtime_median_ms'] / multi['runtime_median_ms']:.1f}). "
            "Đây là quan sát trên bộ ảnh nhỏ này, chưa phải kết luận cho mọi ảnh."
        ),
        "",
        "## E1: ảnh hưởng độ phân giải",
        "",
        "| Ảnh dài/ngắn có nhiễu | Δθ (độ) | Δρ (px) | Đúng/GT | Bỏ sót | Thừa | Sai số góc (độ) | Thời gian (ms) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in records:
        if r["image_id"] == "hough_long_short_noisy" and r["experiment_id"].startswith(
            "E1"
        ):
            lines.append(
                f"| {r['experiment_id']} | {r['delta_theta_deg']:.2f} | {r['delta_rho_px']:.2f} | "
                f"{r['matched_count']}/{r['gt_count']} | {r['missed_count']} | {r['false_count']} | "
                f"{number(r['angle_error_deg'])} | {r['runtime_median_ms']:.2f} |"
            )
    lines += [
        "",
        (
            "Lưới mịn tăng số bin và thời gian. Không phải mọi bước mịn đều giảm sai số "
            "hoặc giảm đường thừa: raster hóa nét 1 px, làm mượt/NMS theo bin và vị trí "
            "đường ảnh hưởng phân bố phiếu. Xem cả accumulator và overlay trong các hình E1, "
            "không đánh giá riêng bằng độ sáng hình hoặc chỉ sai số của đường đã ghép."
        ),
        "",
        "## E2: số tầng và hệ số tinh chỉnh",
        "",
        "| Ảnh dài/ngắn sạch | n | r | Đúng/GT | Sai số góc (độ) | Thời gian (ms) |",
        "|---|---|---|---|---|---|",
    ]
    for r in records:
        if r["image_id"] == "hough_long_short" and r["experiment_id"] == "E2":
            lines.append(
                f"| E2 | {r['n_levels']} | {r['refine_factor']} | {r['matched_count']}/2 | "
                f"{number(r['angle_error_deg'])} | {r['runtime_median_ms']:.2f} |"
            )
    lines += [
        "",
        (
            "n=1 chỉ có tầng thô. Các tầng sau tinh chỉnh riêng ứng viên bằng các điểm "
            "đã bỏ phiếu vào bin cha. Thêm tầng không bảo đảm giảm sai số đều: cửa sổ "
            "rất hẹp và số điểm hỗ trợ giảm có thể làm kết quả bị ảnh hưởng bởi raster hóa. "
            "Đồ thị E2 ghi riêng số đường bỏ sót để tránh hiểu sai khi trung bình góc chỉ "
            "được tính trên đường tìm thấy."
        ),
        "",
        "## E4: bật/tắt gradient",
        "",
        "| Ảnh | Gradient | Đúng/GT | Thừa | Đỉnh/nền | Thời gian (ms) |",
        "|---|---|---|---|---|---|",
    ]
    for r in records:
        if r["experiment_id"] == "E4":
            count = (
                "Không có GT"
                if r["gt_count"] is None
                else f"{r['matched_count']}/{r['gt_count']}"
            )
            lines.append(
                f"| {r['image_id']} | {r['use_gradient']} | {count} | {number(r['false_count'], 0)} | "
                f"{number(r['peak_background_ratio'], 1)} | {r['runtime_median_ms']:.2f} |"
            )
    lines += [
        "",
        (
            "Bỏ phiếu theo gradient loại các góc không phù hợp nên thường làm nền tích "
            "lũy sạch hơn. Tuy nhiên mã vẫn duyệt các bin góc để kiểm tra điều kiện, "
            "nên giảm số phiếu không đồng nghĩa luôn giảm thời gian chạy Python/NumPy. "
            "Không ép kết quả tốc độ theo nhận định lý thuyết."
        ),
        "",
        "## Giới hạn và khác biệt với đề",
        "",
        (
            "- Mã lõi được AI viết theo yêu cầu mới; không đáp ứng quy định không AI "
            "ở mục 5.1 của PDF gốc. Người dùng yêu cầu bỏ ràng buộc AI; chưa có xác nhận giảng viên thay đổi quy định."
        ),
        (
            "- `find_peaks(A,n_peaks,nms_radius=3,smooth_sigma=1.0)` giữ đúng chữ ký đề. "
            "A là ndarray mang trục `rhos/thetas`; nếu nạp A từ NPZ thì gắn lại bằng HoughAccumulator."
        ),
        (
            "- Tinh chỉnh giữ gốc trên trái và cửa sổ đúng `[rho*±dr,theta*±dt]` theo đề. "
            "Chỉ điểm bỏ phiếu vào bin cha tham gia; theta được trải liên tục qua 0/pi "
            "và kết quả đổi dấu rho khi chuẩn hóa."
        ),
        (
            "- Đỉnh/nền trong bảng chính dùng tọa độ đầu ra cuối trên cùng cửa sổ đánh giá "
            "21×17 bin, ±5px/±2°, bước 0,5px/0,25°, mọi phương pháp dùng toàn bộ điểm đầu vào hợp lệ. "
            "Đây là phép đánh giá chung ngoài timing, không phải chạy lại Hough mịn toàn miền. "
            "CSV cũng lưu `native_peak_background_ratio` và `native_accumulator_stage` "
            "trên A thực: global cho Hough chuẩn, cửa sổ cuối cho đa tỉ lệ. "
            "Các miền native khác nhau không được so trực tiếp chỉ bằng tỉ số."
        ),
        (
            "- Tối đa 8 đỉnh cho mọi ảnh; min_votes=1. Đường thừa có thể là cực đại "
            "phụ của một đường thật. Dùng cùng cấu hình và báo false_count, không giấu chúng."
        ),
        (
            "- Gradient synthetic lấy từ đáp án hình học; gradient Sudoku được tính "
            "bằng Canny/Sobel NumPy tự triển khai. Không suy ra hiệu quả trên ảnh thật "
            "chỉ từ gradient lý tưởng."
        ),
        (
            "- Sudoku không có nhãn góc/đường thật: chỉ kiểm tra trực quan, thời gian "
            "và accumulator. Các metric cần GT để trống."
        ),
        (
            "- Dung sai ghép: 5 px rho, 2° theta; nms_radius=3 và smooth_sigma=1 theo bin. "
            "Không có GT match thì sai số góc để trống; không điền bằng 0."
        ),
        "",
        (
            "Toàn bộ số liệu: `results/hough_metrics.csv`; đường phát hiện và ghép: "
            "`results/hough_detections.json`; accumulator chẩn đoán: `results/*_diagnostics.npz`."
        ),
    ]
    (root / "report").mkdir(exist_ok=True)
    (root / "report" / "HOUGH_RESULTS.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def run_all(root=None):
    root = Path(root) if root is not None else Path(__file__).resolve().parents[1]
    results = root / "results"
    results.mkdir(exist_ok=True)
    cases = load_cases(root)
    plan = proposed_plan([case["id"] for case in cases])
    columns = METRIC_COLUMNS + [
        "coarse_peak_count",
        "edge_count",
        "peak_background_basis",
        "refined_local_pbr",
        "native_peak_background_ratio",
        "native_accumulator_stage",
        "output_window_count",
    ]
    records, detections, figures = [], [], []
    for case in cases:
        case_plan = [p for p in plan if p["image_id"] == case["id"]]
        for group in ("E1_theta", "E1_rho", "E2", "E3", "E4"):
            outputs = []
            for config in (p for p in case_plan if p["experiment_id"] == group):
                (lines, diag), timing = benchmark(
                    _operation(case, config), repeat_count=5
                )
                metric = (
                    match_lines(lines, case["truth"])
                    if case["truth"] is not None
                    else {
                        "gt_count": None,
                        "matched_count": None,
                        "missed_count": None,
                        "false_count": None,
                        "angle_error_deg": None,
                        "matches": [],
                    }
                )
                peak_positions = [
                    (rho, theta) for rho, theta, _ in diag["coarse_peaks"]
                ]
                native_ratio = peak_background_ratio(
                    diag["A"], diag["rhos"], diag["thetas"], peak_positions
                )
                ratio = output_peak_background_ratio(
                    case["edges"],
                    case["gradient"] if config["use_gradient"] else None,
                    lines,
                )
                diag["output_windows"] = ratio["windows"]
                final_windows = {
                    local["candidate"]: local for local in diag["refinements"]
                }
                local_peaks, local_backgrounds = [], []
                for local in final_windows.values():
                    measured = peak_background_ratio(
                        local["A"],
                        local["rhos"],
                        local["thetas"],
                        [(local["local_peak_rho"], local["theta"])],
                        rho_radius_px=(local["rhos"][1] - local["rhos"][0]),
                        theta_radius_deg=np.rad2deg(
                            local["thetas"][1] - local["thetas"][0]
                        ),
                    )
                    if (
                        measured["peak_mean"] is not None
                        and measured["background_mean"] is not None
                    ):
                        local_peaks.append(measured["peak_mean"])
                        local_backgrounds.append(measured["background_mean"])
                local_pbr = None
                if local_peaks:
                    numerator, denominator = (
                        float(np.mean(local_peaks)),
                        float(np.mean(local_backgrounds)),
                    )
                    local_pbr = (
                        numerator / denominator
                        if denominator > 0
                        else float("inf")
                        if numerator > 0
                        else None
                    )
                row = {key: config.get(key) for key in columns}
                row.update(
                    {key: value for key, value in metric.items() if key != "matches"}
                )
                row.update(
                    {key: value for key, value in timing.items() if key in columns}
                )
                row.update(
                    delta_theta_deg=float(
                        np.rad2deg(diag["thetas"][1] - diag["thetas"][0])
                    ),
                    delta_rho_px=float(diag["rhos"][1] - diag["rhos"][0]),
                    n_theta=len(diag["thetas"]),
                    n_rho=len(diag["rhos"]),
                    gradient_source=case["gradient_source"]
                    if config["use_gradient"]
                    else "unused",
                    peak_background_ratio=ratio["peak_background_ratio"],
                    accumulator_stage=ratio["stage"],
                    coarse_peak_count=len(peak_positions),
                    edge_count=int(case["edges"].sum()),
                    peak_background_basis="final_outputs_identical_diagnostic_windows",
                    refined_local_pbr=local_pbr,
                    native_peak_background_ratio=local_pbr
                    if final_windows
                    else native_ratio["peak_background_ratio"],
                    native_accumulator_stage="refined_local_final"
                    if final_windows
                    else diag["stage"],
                    output_window_count=len(ratio["windows"]),
                    status="completed",
                )
                row["runtime_samples_ms"] = json.dumps(row["runtime_samples_ms"])
                records.append(row)
                detections.append(
                    {
                        "config_id": config["config_id"],
                        "image_id": case["id"],
                        "lines_rho_px_theta_rad": lines,
                        "matches": metric["matches"],
                    }
                )
                if group != "E2":
                    outputs.append({"row": row, "diagnostics": diag, "lines": lines})
                if group == "E3":
                    _save_diagnostics(root, case, diag, config["method"])
                print(
                    f"{config['config_id']} {case['id']} {group} {config['method']}: "
                    f"{row['runtime_median_ms']:.1f} ms; matched={row['matched_count']}",
                    flush=True,
                )
            if group == "E2":
                figures.append(
                    _save_levels(
                        root,
                        case,
                        [
                            r
                            for r in records
                            if r["image_id"] == case["id"]
                            and r["experiment_id"] == "E2"
                        ],
                    )
                )
            else:
                figures.append(_save_comparison(root, case, group, outputs))
                if group == "E3":
                    figures.append(_save_output_windows(root, case, outputs))
        with (results / "hough_metrics.csv").open(
            "w", newline="", encoding="utf-8"
        ) as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            writer.writerows(records)
    assert len(records) == len(plan) == 22 * len(cases)
    for p in plan:
        p["status"] = "completed"
        if p["image_id"] == "hough_real" and p["use_gradient"]:
            p["gradient_source"] = cases[-1]["gradient_source"]
    with (results / "hough_plan.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=list(dict.fromkeys(key for p in plan for key in p))
        )
        writer.writeheader()
        writer.writerows(plan)
    (results / "hough_detections.json").write_text(
        json.dumps(detections, indent=2), encoding="utf-8"
    )
    environment = {
        "python": sys.version,
        "platform": platform.platform(),
        "packages": {
            name: version(name) for name in ("numpy", "matplotlib", "Pillow", "pytest")
        },
        "timing_scope": "Hough + peak extraction, excluding image preprocessing, rendering and metrics",
        "repeat_count": 5,
        "warmup_count": 1,
        "runtime_spread": "IQR P75-P25",
    }
    (results / "hough_environment.json").write_text(
        json.dumps(environment, indent=2), encoding="utf-8"
    )
    status = {
        "preparation_executed": True,
        "hough_experiments_executed": ["E1", "E2", "E3", "E4"],
        "metrics_rows_created": len(records),
        "experiment_status": {k: "completed" for k in ("E1", "E2", "E3", "E4")},
        "missing_dependencies": [],
        "core_code_written_by_ai": True,
        "original_pdf_no_ai_requirement_met": False,
        "real_preprocessing": "AI-written NumPy Canny/Sobel; permitted by user, instructor acceptance unverified",
        "multiscale_refinement_origin": "top_left_global_pdf_rectangle",
        "pdf_function_signatures_compatible": True,
        "output_quality_metric": "final_outputs_identical_diagnostic_windows",
        "figures": figures,
    }
    (results / "hough_run_status.json").write_text(
        json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_report(root, records)
    return records


if __name__ == "__main__":
    run_all()
