# Ba box filter, Gaussian và Canny — câu hỏi 3.4

Ba box 2D được tính bằng ảnh tích phân, dùng cùng ba bề rộng ở hai trục. Phương sai mỗi box là (w²−1)/12; chọn hai bề rộng lẻ kề nhau để tổng gần sigma². sigma_eff có thể khác sigma vì lượng tử hóa bề rộng, đặc biệt khi sigma nhỏ. Gaussian tham chiếu là kernel giải tích lấy mẫu, cắt tại ceil(4 sigma), chuẩn hóa; không coi ba box là Gaussian chính xác.

Seed 20261018, 3 ảnh 192×256: bậc thang đứng, bậc thang nghiêng 25°, dải sáng rộng 12 px; lấy mẫu 4×4 và thêm nhiễu Gaussian std=6. GT là đường biên liên tục của hình lý tưởng. Loại viền 40 px khỏi phép đo để padding không tạo lợi thế. Cả hai nhánh dùng cùng Sobel tự tính, float64, NMS 4 hướng/hysteresis NumPy, ngưỡng 20/50 và L2; chỉ bước làm mượt khác nhau. Logic NMS/hysteresis dùng lại từ canny_edges của nhóm ở Bài 3, có nguồn AI, sao chép cục bộ để Bài 2 chạy độc lập; không gọi Canny thư viện.

Phép đo kernel là L1/RMSE/relativeL2 của kernel1D đã căn tâm; kernel2D là tích ngoài. Image RMSE/maxabs đo giá trị xám trong nội thất. Khoảng cách GT→detection và detection→GT được báo riêng với recall/precision trong 1 px; không coi việc bỏ mất biên là sai số 0. CSV comparison ghi chênh lệch định vị và recall (box−Gaussian) cho từng sigma/ảnh.

Các sigma đã thử đạt đồng thời mọi ảnh theo tiêu chí thực dụng: **[1.0, 1.4, 2.0, 3.0, 4.0]**. Tiêu chí đặt trước: |chênh mean GT→detection|≤0.25px, |chênh recall|≤0.02, và cả precision/recall của hai nhánh ≥0.95. Đây là ngưỡng thực dụng cho bộ ảnh này, không phải kiểm định ý nghĩa thống kê hoặc một mốc sigma phổ quát. Khi sigma lớn so với dải 12 px, biên gần nhau bị dịch hoặc mất; cần đọc recall cùng sai số. Không kết luận “từ một sigma nào trở lên luôn không có khác biệt”.

Bảng tóm tắt đo được (mean trên 3 ảnh, không dùng thay bảng từng ảnh). Nếu bất kỳ ảnh nào không có biên phát hiện, chênh định vị tổng hợp là NaN (không xác định), không bỏ ảnh thiếu rồi báo trung bình của các ảnh còn lại.

| sigma | kernel relativeL2 | image RMSE | delta mean GT→edge (px) | min recall Gaussian | min recall boxes |
|---:|---:|---:|---:|---:|---:|
| 0.7 | 0.4659 | 2.0762 | +0.0000 | 1.0000 | 1.0000 |
| 1 | 0.2032 | 1.1343 | +0.0000 | 1.0000 | 1.0000 |
| 1.4 | 0.0702 | 0.3108 | +0.0000 | 1.0000 | 1.0000 |
| 2 | 0.0612 | 0.4831 | +0.0000 | 1.0000 | 1.0000 |
| 3 | 0.0944 | 0.7749 | +0.0000 | 1.0000 | 1.0000 |
| 4 | 0.0817 | 0.7748 | +0.0000 | 1.0000 | 1.0000 |
| 6 | 0.0695 | 0.8269 | +0.3139 | 0.4375 | 0.0000 |
| 8 | 0.0357 | 0.3707 | NaN | 0.0000 | 0.0000 |

Nguồn: PDF 3.4 trang 7–8; logic NMS/hysteresis từ canny_edges của nhóm ở Bài 3 (AI-written), sao chép cục bộ; ngưỡng cố định được đặt riêng cho phép so sánh này. Mã/thiết kế thí nghiệm có AI hỗ trợ; người dùng xác nhận chưa chỉnh sửa.
