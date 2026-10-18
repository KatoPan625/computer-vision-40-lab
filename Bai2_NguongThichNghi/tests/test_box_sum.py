import pytest
import numpy as np
from src.integral_image import integral_image, box_sum


@pytest.fixture
def sample_3x3_image():
    return np.array([
        [1, 2, 3],
        [4, 5, 6],
        [7, 8, 9]
    ], dtype=np.int32)


@pytest.fixture
def sample_3x3_integral(sample_3x3_image):
    return integral_image(sample_3x3_image)


def test_box_sum_single_pixel(sample_3x3_integral, sample_3x3_image):
    """Kiểm tra tổng vùng 1 pixel tại tất cả các vị trí."""
    H, W = sample_3x3_image.shape
    for y in range(H):
        for x in range(W):
            total = box_sum(sample_3x3_integral, y, x, y, x)
            assert total == sample_3x3_image[y, x]
            assert isinstance(total, (int, np.integer))


def test_box_sum_2x2(sample_3x3_integral, sample_3x3_image):
    """Kiểm tra tổng vùng 2x2: ví dụ góc trên-trái và góc dưới-phải."""
    # Vùng [0, 1] x [0, 1] -> [1, 2; 4, 5] -> tổng = 12
    assert box_sum(sample_3x3_integral, 0, 0, 1, 1) == 12

    # Vùng [1, 2] x [1, 2] -> [5, 6; 8, 9] -> tổng = 28
    assert box_sum(sample_3x3_integral, 1, 1, 2, 2) == 28


def test_box_sum_entire_image(sample_3x3_integral, sample_3x3_image):
    """Kiểm tra tổng toàn bộ ảnh."""
    total = box_sum(sample_3x3_integral, 0, 0, 2, 2)
    assert total == np.sum(sample_3x3_image)
    assert total == 45


def test_box_sum_four_corners(sample_3x3_integral, sample_3x3_image):
    """Kiểm tra tổng tại 4 góc của ảnh."""
    # Top-Left: (0, 0)
    assert box_sum(sample_3x3_integral, 0, 0, 0, 0) == sample_3x3_image[0, 0]
    # Top-Right: (0, 2)
    assert box_sum(sample_3x3_integral, 0, 2, 0, 2) == sample_3x3_image[0, 2]
    # Bottom-Left: (2, 0)
    assert box_sum(sample_3x3_integral, 2, 0, 2, 0) == sample_3x3_image[2, 0]
    # Bottom-Right: (2, 2)
    assert box_sum(sample_3x3_integral, 2, 2, 2, 2) == sample_3x3_image[2, 2]


def test_box_sum_four_edges(sample_3x3_integral, sample_3x3_image):
    """Kiểm tra vùng nằm trên cạnh trên, cạnh dưới, cạnh trái và cạnh phải."""
    # Top edge (toàn bộ hàng 0): [0, 0] -> [0, 2] => 1 + 2 + 3 = 6
    assert box_sum(sample_3x3_integral, 0, 0, 0, 2) == 6
    assert box_sum(sample_3x3_integral, 0, 0, 0, 2) == np.sum(sample_3x3_image[0, :])

    # Bottom edge (toàn bộ hàng 2): [2, 0] -> [2, 2] => 7 + 8 + 9 = 24
    assert box_sum(sample_3x3_integral, 2, 0, 2, 2) == 24
    assert box_sum(sample_3x3_integral, 2, 0, 2, 2) == np.sum(sample_3x3_image[2, :])

    # Left edge (toàn bộ cột 0): [0, 0] -> [2, 0] => 1 + 4 + 7 = 12
    assert box_sum(sample_3x3_integral, 0, 0, 2, 0) == 12
    assert box_sum(sample_3x3_integral, 0, 0, 2, 0) == np.sum(sample_3x3_image[:, 0])

    # Right edge (toàn bộ cột 2): [0, 2] -> [2, 2] => 3 + 6 + 9 = 18
    assert box_sum(sample_3x3_integral, 0, 2, 2, 2) == 18
    assert box_sum(sample_3x3_integral, 0, 2, 2, 2) == np.sum(sample_3x3_image[:, 2])


def test_box_sum_random_rectangles():
    """Kiểm tra ngẫu nhiên nhiều vùng chữ nhật bất kỳ so với direct sum."""
    rng = np.random.RandomState(42)
    H, W = 15, 20
    img = rng.randint(0, 100, size=(H, W), dtype=np.int32)
    S = integral_image(img)

    for _ in range(50):
        y1, y2 = sorted(rng.randint(0, H, size=2))
        x1, x2 = sorted(rng.randint(0, W, size=2))
        expected = np.sum(img[y1:y2 + 1, x1:x2 + 1])
        calculated = box_sum(S, y1, x1, y2, x2)
        assert calculated == expected
