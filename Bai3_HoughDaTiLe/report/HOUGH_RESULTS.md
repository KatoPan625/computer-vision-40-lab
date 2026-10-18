# Kết quả Hough đa tỉ lệ — An

Đã chạy 132 cấu hình trên 5 ảnh tổng hợp và 1 ảnh Sudoku thật. Mỗi cấu hình có 1 lượt khởi động và 5 lượt đo. Đây là số liệu đo trực tiếp; phần cài đặt và thí nghiệm đều do AI hỗ trợ theo chỉ dẫn mới của người dùng. E1 tắt gradient; E2/E3 bật gradient delta=10° cho mọi phương pháp; E4 so sánh tắt/bật gradient trên cùng edges.

## E3: Hough thô, mịn và đa tỉ lệ

| Ảnh | Phương pháp | Đúng/GT | Bỏ sót | Thừa | Sai số góc (độ) | Đỉnh/nền | Tầng đo | Thời gian (ms) |
|---|---|---|---|---|---|---|---|---|
| hough_near_0005 | coarse | 1/1 | 0 | 0 | 0.500 | 6.4 | output_common_local | 9.96 |
| hough_near_0005 | fine | 1/1 | 0 | 4 | 0.000 | 9.5 | output_common_local | 269.87 |
| hough_near_0005 | multiscale | 1/1 | 0 | 0 | 0.125 | 17.4 | output_common_local | 12.29 |
| hough_near_1795 | coarse | 1/1 | 0 | 0 | 0.500 | 11.5 | output_common_local | 12.34 |
| hough_near_1795 | fine | 1/1 | 0 | 6 | 0.000 | 8.6 | output_common_local | 334.32 |
| hough_near_1795 | multiscale | 1/1 | 0 | 0 | 0.500 | 11.5 | output_common_local | 11.07 |
| hough_long_short | coarse | 2/2 | 0 | 6 | 0.000 | 13.2 | output_common_local | 10.83 |
| hough_long_short | fine | 2/2 | 0 | 6 | 0.125 | 22.0 | output_common_local | 336.52 |
| hough_long_short | multiscale | 2/2 | 0 | 6 | 0.188 | 17.1 | output_common_local | 15.13 |
| hough_long_short_noisy | coarse | 2/2 | 0 | 6 | 0.000 | 12.8 | output_common_local | 12.53 |
| hough_long_short_noisy | fine | 2/2 | 0 | 6 | 0.125 | 21.5 | output_common_local | 318.96 |
| hough_long_short_noisy | multiscale | 2/2 | 0 | 6 | 0.188 | 17.0 | output_common_local | 14.53 |
| hough_mixed_oblique | coarse | 2/2 | 0 | 6 | 0.370 | 10.4 | output_common_local | 10.52 |
| hough_mixed_oblique | fine | 2/2 | 0 | 6 | 0.125 | 22.5 | output_common_local | 295.48 |
| hough_mixed_oblique | multiscale | 2/2 | 0 | 6 | 0.245 | 18.8 | output_common_local | 14.48 |
| hough_real | coarse | Không có GT | — | — | — | 2.8 | output_common_local | 25.93 |
| hough_real | fine | Không có GT | — | — | — | 9.0 | output_common_local | 449.91 |
| hough_real | multiscale | Không có GT | — | — | — | 6.4 | output_common_local | 33.06 |

### A thực của thuật toán: dữ liệu chẩn đoán riêng

Bảng chính ở trên dùng vùng đánh giá chung tại các đường đầu ra cuối. Bảng dưới dùng A thực sự sinh trong thuật toán. Với đa tỉ lệ, lấy A ở tầng cuối của từng ứng viên, không dùng A thô thay thế. Các miền nền native khác nhau nên không dùng riêng bảng này để xếp hạng ba phương pháp.

| Ảnh | Phương pháp | Đỉnh/nền native | Tầng native |
|---|---|---|---|
| hough_near_0005 | coarse | 5199.90 | standard_global |
| hough_near_0005 | fine | 3320.73 | standard_global |
| hough_near_0005 | multiscale | 9.94 | refined_local_final |
| hough_near_1795 | coarse | 3379.57 | standard_global |
| hough_near_1795 | fine | 2320.55 | standard_global |
| hough_near_1795 | multiscale | 13.35 | refined_local_final |
| hough_long_short | coarse | 1270.55 | standard_global |
| hough_long_short | fine | 3261.07 | standard_global |
| hough_long_short | multiscale | 8.45 | refined_local_final |
| hough_long_short_noisy | coarse | 855.96 | standard_global |
| hough_long_short_noisy | fine | 2150.49 | standard_global |
| hough_long_short_noisy | multiscale | 8.58 | refined_local_final |
| hough_mixed_oblique | coarse | 1232.31 | standard_global |
| hough_mixed_oblique | fine | 3209.19 | standard_global |
| hough_mixed_oblique | multiscale | 9.22 | refined_local_final |
| hough_real | coarse | 94.93 | standard_global |
| hough_real | fine | 332.68 | standard_global |
| hough_real | multiscale | 14.30 | refined_local_final |

Ảnh bổ sung có góc pháp tuyến 35,37° và 110,63°, không khớp lưới thô 1°. Sai số góc trung bình đã ghép: thô 0.370°, mịn 0.125°, đa tỉ lệ 0.245°. Các đường thừa/bỏ sót vẫn được báo ở bảng; không đổi GT để ép phương pháp nào thắng.


Trên ảnh dài/ngắn sạch: Hough thô ghép được 2/2 đường; Hough mịn 2/2; đa tỉ lệ 2/2. Đa tỉ lệ mất 15.13 ms, so với 336.52 ms của lưới mịn toàn miền (tỉ số thời gian mịn/đa tỉ lệ 22.2). Đây là quan sát trên bộ ảnh nhỏ này, chưa phải kết luận cho mọi ảnh.

## E1: ảnh hưởng độ phân giải

| Ảnh dài/ngắn có nhiễu | Δθ (độ) | Δρ (px) | Đúng/GT | Bỏ sót | Thừa | Sai số góc (độ) | Thời gian (ms) |
|---|---|---|---|---|---|---|---|
| E1_theta | 0.25 | 1.00 | 2/2 | 0 | 6 | 0.375 | 134.85 |
| E1_theta | 0.50 | 1.00 | 2/2 | 0 | 6 | 0.250 | 62.62 |
| E1_theta | 1.00 | 1.00 | 2/2 | 0 | 6 | 0.000 | 32.46 |
| E1_theta | 2.00 | 1.00 | 2/2 | 0 | 6 | 0.500 | 14.32 |
| E1_rho | 1.00 | 0.50 | 2/2 | 0 | 6 | 0.000 | 62.07 |
| E1_rho | 1.00 | 1.00 | 2/2 | 0 | 6 | 0.000 | 31.87 |
| E1_rho | 1.00 | 2.00 | 1/2 | 1 | 7 | 0.000 | 11.71 |
| E1_rho | 1.00 | 4.00 | 1/2 | 1 | 7 | 0.000 | 6.94 |

Lưới mịn tăng số bin và thời gian. Không phải mọi bước mịn đều giảm sai số hoặc giảm đường thừa: raster hóa nét 1 px, làm mượt/NMS theo bin và vị trí đường ảnh hưởng phân bố phiếu. Xem cả accumulator và overlay trong các hình E1, không đánh giá riêng bằng độ sáng hình hoặc chỉ sai số của đường đã ghép.

## E2: số tầng và hệ số tinh chỉnh

| Ảnh dài/ngắn sạch | n | r | Đúng/GT | Sai số góc (độ) | Thời gian (ms) |
|---|---|---|---|---|---|
| E2 | 1 | 2 | 2/2 | 0.000 | 13.55 |
| E2 | 1 | 4 | 2/2 | 0.000 | 12.58 |
| E2 | 1 | 8 | 2/2 | 0.000 | 12.63 |
| E2 | 2 | 2 | 2/2 | 0.000 | 13.62 |
| E2 | 2 | 4 | 2/2 | 0.250 | 13.71 |
| E2 | 2 | 8 | 2/2 | 0.188 | 15.80 |
| E2 | 3 | 2 | 2/2 | 0.125 | 14.73 |
| E2 | 3 | 4 | 2/2 | 0.250 | 14.18 |
| E2 | 3 | 8 | 2/2 | 0.164 | 15.99 |

n=1 chỉ có tầng thô. Các tầng sau tinh chỉnh riêng ứng viên bằng các điểm đã bỏ phiếu vào bin cha. Thêm tầng không bảo đảm giảm sai số đều: cửa sổ rất hẹp và số điểm hỗ trợ giảm có thể làm kết quả bị ảnh hưởng bởi raster hóa. Đồ thị E2 ghi riêng số đường bỏ sót để tránh hiểu sai khi trung bình góc chỉ được tính trên đường tìm thấy.

## E4: bật/tắt gradient

| Ảnh | Gradient | Đúng/GT | Thừa | Đỉnh/nền | Thời gian (ms) |
|---|---|---|---|---|---|
| hough_near_0005 | False | 1/1 | 7 | 3.2 | 37.80 |
| hough_near_0005 | True | 1/1 | 7 | 3.3 | 35.28 |
| hough_near_1795 | False | 1/1 | 7 | 2.2 | 46.81 |
| hough_near_1795 | True | 1/1 | 7 | 2.2 | 31.13 |
| hough_long_short | False | 2/2 | 6 | 13.7 | 45.06 |
| hough_long_short | True | 2/2 | 6 | 13.7 | 31.38 |
| hough_long_short_noisy | False | 2/2 | 6 | 11.1 | 34.95 |
| hough_long_short_noisy | True | 2/2 | 6 | 13.6 | 31.91 |
| hough_mixed_oblique | False | 2/2 | 6 | 10.2 | 31.51 |
| hough_mixed_oblique | True | 2/2 | 6 | 11.9 | 31.68 |
| hough_real | False | Không có GT | — | 1.8 | 54.54 |
| hough_real | True | Không có GT | — | 3.3 | 42.85 |

Bỏ phiếu theo gradient loại các góc không phù hợp nên thường làm nền tích lũy sạch hơn. Tuy nhiên mã vẫn duyệt các bin góc để kiểm tra điều kiện, nên giảm số phiếu không đồng nghĩa luôn giảm thời gian chạy Python/NumPy. Không ép kết quả tốc độ theo nhận định lý thuyết.

## Giới hạn và khác biệt với đề

- Mã lõi được AI viết theo yêu cầu mới; không đáp ứng quy định không AI ở mục 5.1 của PDF gốc. Người dùng yêu cầu bỏ ràng buộc AI; chưa có xác nhận giảng viên thay đổi quy định.
- `find_peaks(A,n_peaks,nms_radius=3,smooth_sigma=1.0)` giữ đúng chữ ký đề. A là ndarray mang trục `rhos/thetas`; nếu nạp A từ NPZ thì gắn lại bằng HoughAccumulator.
- Tinh chỉnh giữ gốc trên trái và cửa sổ đúng `[rho*±dr,theta*±dt]` theo đề. Chỉ điểm bỏ phiếu vào bin cha tham gia; theta được trải liên tục qua 0/pi và kết quả đổi dấu rho khi chuẩn hóa.
- Đỉnh/nền trong bảng chính dùng tọa độ đầu ra cuối trên cùng cửa sổ đánh giá 21×17 bin, ±5px/±2°, bước 0,5px/0,25°, mọi phương pháp dùng toàn bộ điểm đầu vào hợp lệ. Đây là phép đánh giá chung ngoài timing, không phải chạy lại Hough mịn toàn miền. CSV cũng lưu `native_peak_background_ratio` và `native_accumulator_stage` trên A thực: global cho Hough chuẩn, cửa sổ cuối cho đa tỉ lệ. Các miền native khác nhau không được so trực tiếp chỉ bằng tỉ số.
- Tối đa 8 đỉnh cho mọi ảnh; min_votes=1. Đường thừa có thể là cực đại phụ của một đường thật. Dùng cùng cấu hình và báo false_count, không giấu chúng.
- Gradient synthetic lấy từ đáp án hình học; gradient Sudoku được tính bằng Canny/Sobel NumPy tự triển khai. Không suy ra hiệu quả trên ảnh thật chỉ từ gradient lý tưởng.
- Sudoku không có nhãn góc/đường thật: chỉ kiểm tra trực quan, thời gian và accumulator. Các metric cần GT để trống.
- Dung sai ghép: 5 px rho, 2° theta; nms_radius=3 và smooth_sigma=1 theo bin. Không có GT match thì sai số góc để trống; không điền bằng 0.

Toàn bộ số liệu: `results/hough_metrics.csv`; đường phát hiện và ghép: `results/hough_detections.json`; accumulator chẩn đoán: `results/*_diagnostics.npz`.
