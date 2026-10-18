import argparse
import sys
import numpy as np
import cv2
from src.integral_image import integral_image, box_sum, local_mean_std


def run_demo(image_path: str = None, radius: int = 2):
    """
    Demo các chức năng chính:
    1. integral_image
    2. box_sum
    3. local_mean_std
    """
    print("=" * 60)
    print("DEMO: Integral Image and Local Statistics")
    print("=" * 60)

    # 1. Đọc hoặc tạo ảnh xám mẫu
    if image_path:
        print(f"Loading image from: {image_path}")
        img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(f"Could not load image from '{image_path}'.")
    else:
        print("No image provided. Generating synthetic test image (8x8)...")
        # Tạo ảnh 8x8 có gradient giá trị
        img = np.array([
            [10, 20, 30, 40, 50, 60, 70, 80],
            [15, 25, 35, 45, 55, 65, 75, 85],
            [20, 30, 40, 50, 60, 70, 80, 90],
            [25, 35, 45, 55, 65, 75, 85, 95],
            [30, 40, 50, 60, 70, 80, 90, 100],
            [35, 45, 55, 65, 75, 85, 95, 105],
            [40, 50, 60, 70, 80, 90, 100, 110],
            [45, 55, 65, 75, 85, 95, 105, 115]
        ], dtype=np.uint8)

    H, W = img.shape
    print(f"Input image shape: {img.shape}, dtype: {img.dtype}")
    print("\nInput Image:")
    print(img)

    # 2. Tạo ảnh tích phân
    S = integral_image(img)
    print(f"\nIntegral Image shape: {S.shape}, dtype: {S.dtype}")
    print("Integral Image (top 5x5 sub-matrix):")
    print(S[:min(5, H + 1), :min(5, W + 1)])

    # 3. Tính box_sum
    # Ví dụ vùng chữ nhật [1, 3] x [1, 3]
    y1, x1, y2, x2 = min(1, H - 1), min(1, W - 1), min(3, H - 1), min(3, W - 1)
    sub_sum = box_sum(S, y1, x1, y2, x2)
    direct_sum = int(np.sum(img[y1:y2 + 1, x1:x2 + 1]))
    print(f"\nBox sum for region [{y1}:{y2}, {x1}:{x2}]:")
    print(f"  Calculated via Integral Image: {sub_sum}")
    print(f"  Calculated directly:           {direct_sum}")
    assert sub_sum == direct_sum, "Box sum mismatch!"

    # 4. Tính local_mean_std
    print(f"\nCalculating Local Mean and Std with radius = {radius} (window {2*radius+1}x{2*radius+1})...")
    mean_map, std_map = local_mean_std(img, radius=radius)
    print(f"Mean map shape: {mean_map.shape}, dtype: {mean_map.dtype}")
    print(f"Std map shape:  {std_map.shape}, dtype: {std_map.dtype}")

    print("\nLocal Mean Map (rounded):")
    print(np.round(mean_map, 2))

    print("\nLocal Std Map (rounded):")
    print(np.round(std_map, 2))
    print("\n" + "=" * 60)
    print("Demo completed successfully!")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Integral Image & Local Statistics CLI")
    parser.add_argument("--demo", action="store_true", default=True, help="Run standard demo (default: True)")
    parser.add_argument("--benchmark", action="store_true", help="Run benchmark suite")
    parser.add_argument("--image", type=str, default=None, help="Path to input image file (optional)")
    parser.add_argument("--radius", type=int, default=1, help="Radius for local statistics (default: 1)")

    args = parser.parse_args()

    if args.benchmark:
        from benchmarks.benchmark import run_benchmark
        run_benchmark()
    else:
        run_demo(image_path=args.image, radius=args.radius)
