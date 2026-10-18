import pytest
import numpy as np
from src.integral_image import integral_image, box_sum, local_mean_std
from src.baseline import local_mean_naive, local_mean_box_filter, local_mean_integral


def test_invalid_input_types():
    """Kiểm tra ngoại lệ khi đầu vào sai kiểu dữ liệu."""
    with pytest.raises(TypeError, match="must be a numpy.ndarray"):
        integral_image([[1, 2], [3, 4]])  # list thay vì ndarray

    with pytest.raises(TypeError, match="must be a numpy.ndarray"):
        box_sum("not_an_array", 0, 0, 1, 1)

    with pytest.raises(TypeError, match="must be an integer"):
        box_sum(np.zeros((3, 3)), 0.5, 0, 1, 1)

    with pytest.raises(TypeError, match="must be an integer"):
        local_mean_std(np.zeros((3, 3)), radius=1.5)


def test_invalid_dimensions():
    """Kiểm tra mảng 1D hoặc 3D (không phải 2D)."""
    img_1d = np.array([1, 2, 3])
    img_3d = np.zeros((3, 3, 3))

    with pytest.raises(ValueError, match="must be a 2D array"):
        integral_image(img_1d)

    with pytest.raises(ValueError, match="must be a 2D array"):
        integral_image(img_3d)

    with pytest.raises(ValueError, match="must be a 2D array"):
        local_mean_std(img_1d, 1)

    with pytest.raises(ValueError, match="must be 2D"):
        box_sum(np.zeros((3, 3, 3)), 0, 0, 1, 1)


def test_empty_images():
    """Kiểm tra ảnh có kích thước rỗng (0x0, 0x5, 5x0)."""
    with pytest.raises(ValueError, match="must not be empty"):
        integral_image(np.empty((0, 0)))

    with pytest.raises(ValueError, match="must not be empty"):
        integral_image(np.empty((0, 5)))

    with pytest.raises(ValueError, match="must not be empty"):
        local_mean_std(np.empty((5, 0)), radius=1)


def test_invalid_radius():
    """Kiểm tra radius âm."""
    img = np.ones((4, 4))
    with pytest.raises(ValueError, match="Radius must be non-negative"):
        local_mean_std(img, radius=-1)

    with pytest.raises(ValueError, match="Radius must be non-negative"):
        local_mean_naive(img, radius=-2)

    with pytest.raises(ValueError, match="Radius must be non-negative"):
        local_mean_box_filter(img, radius=-1)

    with pytest.raises(ValueError, match="Radius must be non-negative"):
        local_mean_integral(img, radius=-1)


def test_box_sum_invalid_coordinates():
    """Kiểm tra tọa độ box_sum đảo ngược hoặc vượt ra ngoài biên ảnh gốc."""
    S = integral_image(np.ones((4, 5)))  # Ảnh gốc 4x5, S là 5x6

    # y1 > y2
    with pytest.raises(ValueError, match="Invalid bounding box"):
        box_sum(S, 2, 1, 1, 1)

    # x1 > x2
    with pytest.raises(ValueError, match="Invalid bounding box"):
        box_sum(S, 0, 3, 2, 2)

    # y1 âm
    with pytest.raises(ValueError, match="out of bounds"):
        box_sum(S, -1, 0, 2, 2)

    # y2 >= H (H=4, y2=4 là vượt quá chỉ số tối đa 3)
    with pytest.raises(ValueError, match="out of bounds"):
        box_sum(S, 0, 0, 4, 3)

    # x2 >= W (W=5, x2=5 là vượt quá chỉ số tối đa 4)
    with pytest.raises(ValueError, match="out of bounds"):
        box_sum(S, 0, 0, 3, 5)


def test_small_integral_shape_for_box_sum():
    """Kiểm tra ma trận S quá nhỏ (< 2x2)."""
    S_small = np.zeros((1, 1))
    with pytest.raises(ValueError, match="must be at least"):
        box_sum(S_small, 0, 0, 0, 0)
