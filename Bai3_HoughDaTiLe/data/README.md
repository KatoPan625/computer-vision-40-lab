# Dữ liệu Hough — An

| image_id | H×W | Góc pháp tuyến / đoạn | Nguồn |
|---|---|---|---|
| hough_near_0005 | 384×512 | 0.5°, dài320px, tâm(140,192) | Tự tạo |
| hough_near_1795 | 384×512 | 179.5°, dài320px, tâm(350,192) | Tự tạo |
| hough_long_short | 384×512 | 35° dài300px,110° dài35px | Tự tạo |
| hough_long_short_noisy | 384×512 | Cùng GT ảnh dài/ngắn sạch | Seed40, Gaussian σ15,120 edge nhiễu |
| hough_mixed_oblique | 384×512 | 35.37° dài320px,110.63° dài30px | Tự tạo, góc không trùng lưới thô |
| hough_real | 563×558 | Sudoku, không có GT đường/góc | data/originals/sudoku.png |

5 ảnh tổng hợp chứa 8 đường GT; nền20, đường240, nét1px. `hough_gt.csv` lưu `image_id,line_id,rho_px,theta_deg,length_px` trước raster hóa. Manifest lưu tâm, đầu mút float, seed, nguồn gradient, số biên và SHA256. `hough_experiments.prepare_data('data')` tái tạo bộ dữ liệu; không dùng trong timing. Notebook dùng bộ dữ liệu đã lưu, không tải mạng.

Mỗi NPZ có edges bool và grad_dir float64 radian, cùng `(H,W)`. Synthetic edges từ đoạn raster và outlier, không phải Canny trên PNG. Gradient đường lấy từ GT, gradient outlier ngẫu nhiên; ngoài edge đặt0. Nhiễu cường độ và120 outlier được thêm riêng. Không suy ra chất lượng Canny thực từ ca gradient lý tưởng.

Ảnh thật là bản xám của [OpenCV Sudoku sample](https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/sudoku.png), Pillow convert L, không resize/crop; ảnh gốc giữ nguyên. Hash gốc: `3cd9ab173f7178c0a16bba9f867062b58b5d60918d5aeb8ced85cba0b24c353a`. Thông tin nguồn ban đầu trong data/originals/README_NGUON_ANH.md; chưa xác minh thêm giấy phép riêng của ảnh.

`load_cases` tạo `hough_real.npz` bằng Canny NumPy: Gaussian sigma1, Sobel, NMS4 hướng, hysteresis; high=percentile85 của magnitude NMS dương, low=0.4high. Đây là mã AI theo quyền người dùng, không gọi OpenCV Canny. Không chờ “Phần A” của bài trước; nhóm có thể thay tiền xử lý khi công bố nguồn/cấu hình và chạy lại toàn bộ so sánh trên cùng edges.
