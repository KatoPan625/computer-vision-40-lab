import pytest
import numpy as np
from src.integral_image import integral_image


def test_integral_image_known_3x3():
    """Kiểm tra ảnh tích phân với ma trận 3x3 đã biết trước giá trị từ 1 đến 9."""
    img = np.array([
        [1, 2, 3],
        [4, 5, 6],
        [7, 8, 9]
    ], dtype=np.int32)

    # Kỳ vọng ma trận tích phân kích thước 4x4
    expected = np.array([
        [ 0,  0,  0,  0],
        [ 0,  1,  3,  6],
        [ 0,  5, 12, 21],
        [ 0, 12, 27, 45]
    ], dtype=np.int64)

    S = integral_image(img)

    assert S.shape == (4, 4)
    assert S.dtype == np.int64
    np.testing.assert_array_equal(S, expected)


def test_integral_image_first_row_and_col_zeros():
    """Kiểm tra toàn bộ hàng 0 và cột 0 của ảnh tích phân đều bằng 0."""
    np.random.seed(42)
    img = np.random.randint(0, 255, size=(10, 15), dtype=np.uint8)
    S = integral_image(img)

    assert S.shape == (11, 16)
    assert S.dtype == np.int64
    np.testing.assert_array_equal(S[0, :], 0)
    np.testing.assert_array_equal(S[:, 0], 0)


def test_integral_image_random_comparison():
    """Kiểm tra ảnh tích phân ngẫu nhiên với định nghĩa trực tiếp: S[y, x] = sum(img[0:y, 0:x])."""
    rng = np.random.RandomState(12345)
    img = rng.randint(0, 100, size=(8, 7), dtype=np.int32)
    S = integral_image(img)

    for y in range(img.shape[0] + 1):
        for x in range(img.shape[1] + 1):
            expected_sum = np.sum(img[:y, :x])
            assert S[y, x] == expected_sum


def test_integral_image_does_not_mutate_input():
    """Kiểm tra hàm không làm thay đổi mảng đầu vào."""
    img = np.array([[10, 20], [30, 40]], dtype=np.int16)
    img_copy = img.copy()

    _ = integral_image(img)

    np.testing.assert_array_equal(img, img_copy)
