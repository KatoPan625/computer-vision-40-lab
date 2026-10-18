import cv2
import numpy as np


def local_mean_naive(img: np.ndarray, radius: int) -> np.ndarray:
    """
    Tính trung bình cục bộ bằng phương pháp Naive (duyệt từng pixel và từng pixel trong cửa sổ).
    
    Quy tắc xử lý biên:
    Với pixel (y, x), cửa sổ lân cận được cắt tại biên ảnh:
        r1 = max(0, y - radius), r2 = min(H - 1, y + radius)
        c1 = max(0, x - radius), c2 = min(W - 1, x + radius)
    Chỉ tính trung bình trên các pixel thực sự thuộc [r1, r2] x [c1, c2].

    Args:
        img: np.ndarray 2 chiều (ảnh xám).
        radius: Bán kính lân cận (radius >= 0).

    Returns:
        np.ndarray: ma trận float64 cùng kích thước với img.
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

    img_float = img.astype(np.float64, copy=False)
    out = np.zeros((H, W), dtype=np.float64)

    for y in range(H):
        r1 = max(0, y - radius)
        r2 = min(H - 1, y + radius)
        for x in range(W):
            c1 = max(0, x - radius)
            c2 = min(W - 1, x + radius)
            # Lấy vùng chữ nhật thực tế
            window = img_float[r1:r2 + 1, c1:c2 + 1]
            out[y, x] = np.mean(window)

    return out


def local_mean_box_filter(img: np.ndarray, radius: int) -> np.ndarray:
    """
    Tính trung bình cục bộ sử dụng OpenCV boxFilter với normalize=False,
    sau đó chuẩn hóa bằng số pixel hợp lệ tại từng vị trí để khớp chính xác
    quy tắc xử lý biên (chỉ tính pixel thực tế nằm trong ảnh).

    Lưu ý về cv2.boxFilter:
    - Nếu dùng normalize=True với BORDER_CONSTANT (0) hoặc BORDER_REPLICATE,
      trọng số biên sẽ không khớp quy tắc chuẩn của bài toán (tính trung bình
      chỉ trên các pixel thực tế của ảnh, không đệm thêm hoặc nhân chia cho diện tích cố định).
    - Do đó, ta tính tổng bằng cv2.boxFilter(..., normalize=False, borderType=cv2.BORDER_CONSTANT)
      với giá trị đệm ngoài là 0.
    - Đồng thời, tạo một mặt nạ ones kích thước ảnh, chạy cv2.boxFilter tương tự để tính số pixel hợp lệ N.
    - Kết quả = sum_filtered / count_filtered.

    Args:
        img: np.ndarray 2 chiều (ảnh xám).
        radius: Bán kính lân cận (radius >= 0).

    Returns:
        np.ndarray: ma trận float64 cùng kích thước với img.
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

    ksize = 2 * radius + 1
    ksize_tuple = (ksize, ksize)

    img_float = img.astype(np.float64, copy=False)

    # Tính tổng cục bộ với borderType=BORDER_CONSTANT (đệm giá trị 0 ngoài biên)
    sum_img = cv2.boxFilter(
        img_float,
        ddepth=cv2.CV_64F,
        ksize=ksize_tuple,
        normalize=False,
        borderType=cv2.BORDER_CONSTANT
    )

    # Tính số pixel thực sự đóng góp trong mỗi cửa sổ
    # Tạo mảng ones_like và áp dụng cùng bộ lọc
    ones_mask = np.ones((H, W), dtype=np.float64)
    count_img = cv2.boxFilter(
        ones_mask,
        ddepth=cv2.CV_64F,
        ksize=ksize_tuple,
        normalize=False,
        borderType=cv2.BORDER_CONSTANT
    )

    out = sum_img / count_img
    return out


def local_mean_integral(img: np.ndarray, radius: int) -> np.ndarray:
    """
    Tính trung bình cục bộ sử dụng ảnh tích phân (Integral Image).

    Args:
        img: np.ndarray 2 chiều (ảnh xám).
        radius: Bán kính lân cận (radius >= 0).

    Returns:
        np.ndarray: ma trận float64 cùng kích thước với img.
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

    img_float = img.astype(np.float64, copy=False)
    
    # 1. Tạo ảnh tích phân kích thước (H+1, W+1)
    S = np.zeros((H + 1, W + 1), dtype=np.float64)
    S[1:, 1:] = np.cumsum(np.cumsum(img_float, axis=0), axis=1)

    # 2. Vectorized calculation cửa sổ cho từng pixel
    y_idx = np.arange(H)
    x_idx = np.arange(W)

    r1 = np.clip(y_idx - radius, 0, H - 1)[:, None]
    r2 = np.clip(y_idx + radius, 0, H - 1)[:, None]
    c1 = np.clip(x_idx - radius, 0, W - 1)[None, :]
    c2 = np.clip(x_idx + radius, 0, W - 1)[None, :]

    N = ((r2 - r1 + 1) * (c2 - c1 + 1)).astype(np.float64)
    sums = S[r2 + 1, c2 + 1] - S[r1, c2 + 1] - S[r2 + 1, c1] + S[r1, c1]

    out = sums / N
    return out
