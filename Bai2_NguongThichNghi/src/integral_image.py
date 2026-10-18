import numpy as np
from typing import Tuple


def integral_image(img: np.ndarray) -> np.ndarray:
    """
    Tạo ảnh tích phân (Integral Image / Summed-Area Table) từ ảnh 2D đầu vào.

    Quy ước:
    - Kích thước đầu ra: (H + 1, W + 1) với H, W là chiều cao và chiều rộng của ảnh.
    - Hàng 0 và Cột 0 toàn bộ bằng 0.
    - S[y, x] = tổng tất cả các pixel img[i, j] với 0 <= i < y và 0 <= j < x.
    - Kiểu dữ liệu đầu ra: np.int64 để chống tràn số nguyên.

    Công thức đệ quy:
        S[y, x] = img[y-1, x-1] + S[y-1, x] + S[y, x-1] - S[y-1, x-1]
    Hoặc tính tích lũy nhanh bằng cumsum theo trục y và trục x:
        S[1:, 1:] = np.cumsum(np.cumsum(img.astype(np.int64), axis=0), axis=1)

    Độ phức tạp thời gian: O(H * W)
    Độ phức tạp không gian: O(H * W)

    Args:
        img: np.ndarray 2 chiều (ảnh xám).

    Returns:
        np.ndarray kích thước (H + 1, W + 1), dtype int64.

    Raises:
        TypeError: Nếu img không phải np.ndarray.
        ValueError: Nếu img không phải mảng 2 chiều hoặc có kích thước rỗng (H==0 hoặc W==0).
    """
    if not isinstance(img, np.ndarray):
        raise TypeError("Input 'img' must be a numpy.ndarray.")
    if img.ndim != 2:
        raise ValueError(f"Input 'img' must be a 2D array, got {img.ndim}D array.")
    H, W = img.shape
    if H == 0 or W == 0:
        raise ValueError(f"Input 'img' must not be empty. Shape received: ({H}, {W}).")

    # Tạo bảng tích phân kích thước (H+1, W+1), dtype int64 với hàng đầu và cột đầu bằng 0
    S = np.zeros((H + 1, W + 1), dtype=np.int64)

    # Chuyển đổi sang int64 trước khi cộng tích lũy để tránh tràn số
    img_int64 = img.astype(np.int64, copy=True)

    # Tính tổng tích lũy bằng np.cumsum theo hàng rồi theo cột (vectorized, hiệu năng cao)
    S[1:, 1:] = np.cumsum(np.cumsum(img_int64, axis=0), axis=1)

    return S


def box_sum(S: np.ndarray, y1, x1, y2, x2):
    """Inclusive rectangle sums with NumPy broadcasting (AI-assisted revision).

    Coordinates accept integer scalars or integer array-like inputs. Four
    scalar/0D coordinates return a Python int; otherwise the result is an array
    with their broadcast shape. Invalid entries reject the entire batch.
    Work is O(1) per rectangle, independent of its area.
    """
    if not isinstance(S, np.ndarray):
        raise TypeError("Input 'S' must be a numpy.ndarray.")
    if S.ndim != 2:
        raise ValueError("Integral image 'S' must be 2D.")
    if min(S.shape) < 2:
        raise ValueError("Integral image 'S' shape must be at least (2, 2).")
    coords = []
    for name, value in [('y1', y1), ('x1', x1), ('y2', y2), ('x2', x2)]:
        arr = np.asarray(value)
        if arr.dtype.kind not in 'iu':
            raise TypeError(f"Coordinate '{name}' must be an integer or an integer array.")
        coords.append(arr)
    try:
        y1, x1, y2, x2 = np.broadcast_arrays(*coords)
    except ValueError as exc:
        raise ValueError('Coordinate shapes must be broadcast-compatible.') from exc
    if np.any(y1 > y2) or np.any(x1 > x2):
        raise ValueError('Invalid bounding box coordinates: starts exceed ends.')
    h, w = S.shape[0]-1, S.shape[1]-1
    # Validate before converting unsigned indices or adding 1.
    if any(np.any(arr < 0) or np.any(arr >= limit)
           for arr, limit in [(y1,h),(y2,h),(x1,w),(x2,w)]):
        raise ValueError('Coordinates out of bounds for original image.')
    y1,x1,y2,x2 = [arr.astype(np.intp, copy=False) for arr in (y1,x1,y2,x2)]
    result = S[y2+1,x2+1]-S[y1,x2+1]-S[y2+1,x1]+S[y1,x1]
    return int(result) if result.ndim == 0 else result


def local_mean_std(img: np.ndarray, radius: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Tính kỳ vọng (mean) và độ lệch chuẩn (std) cục bộ trong cửa sổ kích thước (2*radius + 1)
    cho từng pixel sử dụng 2 ảnh tích phân: S1 (từ img) và S2 (từ img²).

    Xử lý biên:
    Với pixel (y, x), cửa sổ cục bộ là [r1, r2] x [c1, c2] với:
        r1 = max(0, y - radius)
        r2 = min(H - 1, y + radius)
        c1 = max(0, x - radius)
        c2 = min(W - 1, x + radius)
    Số lượng pixel hợp lệ thực tế trong cửa sổ:
        N = (r2 - r1 + 1) * (c2 - c1 + 1)
    
    Công thức:
        Mean E[X] = Sum1 / N
        Mean E[X²] = Sum2 / N
        Phương sai tổng thể: Var = E[X²] - (E[X])²
        Để tránh sai số dấu phẩy động làm Var < 0, ta chặn dưới: Var = max(0.0, Var)
        Std = sqrt(Var)

    Độ phức tạp thời gian: O(H * W) độc lập với radius.
    Độ phức tạp không gian: O(H * W)

    Args:
        img: np.ndarray 2 chiều (ảnh xám).
        radius: Bán kính lân cận (radius >= 0).

    Returns:
        Tuple[np.ndarray, np.ndarray]: (mean_map, std_map), cả hai đều là float64 cùng shape với img.

    Raises:
        TypeError: Nếu img không phải np.ndarray hoặc radius không phải số nguyên.
        ValueError: Nếu img không phải 2D, img rỗng hoặc radius < 0.
    """
    if not isinstance(img, np.ndarray):
        raise TypeError("Input 'img' must be a numpy.ndarray.")
    if img.ndim != 2:
        raise ValueError(f"Input 'img' must be a 2D array, got {img.ndim}D array.")
    H, W = img.shape
    if H == 0 or W == 0:
        raise ValueError(f"Input 'img' must not be empty. Shape received: ({H}, {W}).")

    if not isinstance(radius, (int, np.integer)):
        raise TypeError(f"Radius must be an integer, got {type(radius)}.")
    radius = int(radius)
    if radius < 0:
        raise ValueError(f"Radius must be non-negative, got {radius}.")

    # Tính hai ảnh tích phân: S1 cho img, S2 cho img^2
    # Ép kiểu int64/float64 thích hợp để tránh tràn số
    # Để an toàn cho cả trường hợp img là int hoặc float:
    # Nếu là float, S tính bằng float64; nếu là int, S tính bằng int64 hoặc float64.
    # Dùng float64 cho S2 và S1 khi tính toán chuẩn để tránh tràn nếu img có giá trị lớn
    img_float = img.astype(np.float64, copy=False)
    
    # Tạo bảng tích phân S1 (H+1, W+1)
    S1 = np.zeros((H + 1, W + 1), dtype=np.float64)
    S1[1:, 1:] = np.cumsum(np.cumsum(img_float, axis=0), axis=1)

    # Tạo bảng tích phân S2 cho img^2
    S2 = np.zeros((H + 1, W + 1), dtype=np.float64)
    S2[1:, 1:] = np.cumsum(np.cumsum(img_float ** 2, axis=0), axis=1)

    # Vectorized computation của tọa độ cửa sổ cho tất cả các pixel (y, x)
    y_idx = np.arange(H)
    x_idx = np.arange(W)

    r1 = np.clip(y_idx - radius, 0, H - 1)
    r2 = np.clip(y_idx + radius, 0, H - 1)
    c1 = np.clip(x_idx - radius, 0, W - 1)
    c2 = np.clip(x_idx + radius, 0, W - 1)

    # Meshgrid để vectorized hóa phép tính 2D
    # r1, r2 có shape (H, 1), c1, c2 có shape (1, W)
    r1 = r1[:, None]
    r2 = r2[:, None]
    c1 = c1[None, :]
    c2 = c2[None, :]

    # Diện tích thực tế N của từng cửa sổ
    N = ((r2 - r1 + 1) * (c2 - c1 + 1)).astype(np.float64)

    # Vectorized box_sum cho S1 và S2:
    # Sum = S[r2 + 1, c2 + 1] - S[r1, c2 + 1] - S[r2 + 1, c1] + S[r1, c1]
    # Do r và c là broadcastable arrays (H, 1) và (1, W), ta có thể lấy chỉ số trực tiếp
    sum1 = S1[r2 + 1, c2 + 1] - S1[r1, c2 + 1] - S1[r2 + 1, c1] + S1[r1, c1]
    sum2 = S2[r2 + 1, c2 + 1] - S2[r1, c2 + 1] - S2[r2 + 1, c1] + S2[r1, c1]

    mean_map = sum1 / N
    mean_sq_map = sum2 / N

    # Phương sai Var = E[X^2] - (E[X])^2
    var_map = mean_sq_map - (mean_map ** 2)

    # Chặn dưới tại 0.0 để tránh số âm do sai số dấu phẩy động
    var_map = np.maximum(0.0, var_map)

    std_map = np.sqrt(var_map)

    return mean_map, std_map
