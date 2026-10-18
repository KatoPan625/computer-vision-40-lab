import pytest
import numpy as np
from src.integral_image import local_mean_std
from src.baseline import local_mean_naive, local_mean_box_filter, local_mean_integral


def naive_mean_std_reference(img: np.ndarray, radius: int):
    """
    Hàm tham chiếu tính mean và std bằng vòng lặp hoàn toàn độc lập,
    dùng công thức chuẩn phương sai tổng thể E[x^2] - (E[x])^2 và ddof=0.
    """
    H, W = img.shape
    mean_ref = np.zeros((H, W), dtype=np.float64)
    std_ref = np.zeros((H, W), dtype=np.float64)

    for y in range(H):
        r1 = max(0, y - radius)
        r2 = min(H - 1, y + radius)
        for x in range(W):
            c1 = max(0, x - radius)
            c2 = min(W - 1, x + radius)
            window = img[r1:r2 + 1, c1:c2 + 1].astype(np.float64)
            # Dùng np.std với ddof=0 (population standard deviation)
            mean_ref[y, x] = np.mean(window)
            std_ref[y, x] = np.std(window, ddof=0)

    return mean_ref, std_ref


def test_mean_std_radius_zero():
    """Kiểm tra radius = 0: mean đúng bằng ảnh gốc, std phải bằng 0."""
    img = np.array([
        [10, 20, 30],
        [40, 50, 60]
    ], dtype=np.float64)

    mean_map, std_map = local_mean_std(img, radius=0)

    np.testing.assert_allclose(mean_map, img, atol=1e-12)
    np.testing.assert_allclose(std_map, np.zeros_like(img), atol=1e-12)


def test_mean_std_constant_image():
    """Kiểm tra ảnh có giá trị pixel không đổi (constant image): mean = hằng số, std = 0."""
    img = np.full((12, 14), fill_value=42.0, dtype=np.float64)

    mean_map, std_map = local_mean_std(img, radius=2)

    np.testing.assert_allclose(mean_map, 42.0, atol=1e-12)
    np.testing.assert_allclose(std_map, 0.0, atol=1e-12)


def test_mean_std_all_zeros():
    """Kiểm tra ảnh toàn số 0: mean = 0, std = 0."""
    img = np.zeros((10, 10), dtype=np.float64)

    mean_map, std_map = local_mean_std(img, radius=3)

    np.testing.assert_allclose(mean_map, 0.0, atol=1e-12)
    np.testing.assert_allclose(std_map, 0.0, atol=1e-12)


def test_mean_std_1x1_image():
    """Kiểm tra ảnh 1x1: mean bằng chính giá trị đó, std = 0."""
    img = np.array([[123.45]], dtype=np.float64)

    mean_map, std_map = local_mean_std(img, radius=1)

    assert mean_map.shape == (1, 1)
    assert std_map.shape == (1, 1)
    np.testing.assert_allclose(mean_map[0, 0], 123.45, atol=1e-12)
    np.testing.assert_allclose(std_map[0, 0], 0.0, atol=1e-12)


def test_mean_std_radius_larger_than_image():
    """Kiểm tra khi radius lớn hơn kích thước ảnh: mọi pixel đều tính trên toàn bộ ảnh."""
    rng = np.random.RandomState(42)
    img = rng.uniform(0, 255, size=(5, 5))

    mean_map, std_map = local_mean_std(img, radius=100)

    expected_mean = np.mean(img)
    expected_std = np.std(img, ddof=0)

    np.testing.assert_allclose(mean_map, expected_mean, atol=1e-10)
    np.testing.assert_allclose(std_map, expected_std, atol=1e-10)


def test_mean_std_vs_reference_random_seed():
    """So sánh kết quả local_mean_std với phương pháp tính trực tiếp độc lập trên ảnh ngẫu nhiên."""
    rng = np.random.RandomState(999)
    img = rng.randint(0, 256, size=(16, 20)).astype(np.float64)

    for radius in [1, 2, 4]:
        ref_mean, ref_std = naive_mean_std_reference(img, radius)
        calc_mean, calc_std = local_mean_std(img, radius)

        assert calc_mean.dtype == np.float64
        assert calc_std.dtype == np.float64
        np.testing.assert_allclose(calc_mean, ref_mean, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(calc_std, ref_std, rtol=1e-10, atol=1e-10)


def test_three_baseline_methods_equivalence():
    """Đối chiếu 3 phương pháp local_mean: Naive, Box Filter (OpenCV) và Integral Image."""
    rng = np.random.RandomState(2026)
    img = rng.randint(0, 256, size=(25, 30)).astype(np.float64)

    for radius in [1, 3, 5]:
        mean_naive = local_mean_naive(img, radius)
        mean_box = local_mean_box_filter(img, radius)
        mean_integral = local_mean_integral(img, radius)

        # Cả ba phải cùng shape, float64 và kết quả tương đương
        assert mean_naive.shape == img.shape
        assert mean_box.shape == img.shape
        assert mean_integral.shape == img.shape

        assert mean_naive.dtype == np.float64
        assert mean_box.dtype == np.float64
        assert mean_integral.dtype == np.float64

        np.testing.assert_allclose(mean_naive, mean_box, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(mean_naive, mean_integral, rtol=1e-10, atol=1e-10)
