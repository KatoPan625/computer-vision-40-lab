# Thí nghiệm ngưỡng thích nghi

- Notebook chính: ../Bai2_NguongThichNghi.ipynb
- Xem ngay: ../results/adaptive_threshold/experiments.html
- Chạy lại: `py -3 scripts/run_experiments.py`

Ảnh gốc được đọc từ data/. Hai biến thể được tái tạo từ ảnh gốc và lưu cùng thư mục: derived_sudoku_thick_digit.png (cắt số 6, phóng to, làm dày nét) và derived_smarties_flat_noise.png (giảm sáng và thêm nhiễu có seed). Cách tạo ghi rõ trong data/derived_images.json. Không sửa ảnh gốc.

Hai minh họa bắt buộc có ở required_thick_digit_grid.png và required_flat_background_roi.png. Bảng background_roi_metrics.csv chỉ đo vùng nền đã đánh dấu; không suy diễn độ chính xác toàn ảnh. sudoku_region_comparison.png đối chiếu riêng vùng bóng, vùng sáng và nét mảnh. Nhận xét nằm trong notebook và HTML.

## Tình trạng convolve2d Phần A

Đã nối trực tiếp `src/convolve2d_numpy.py`, hàm `convolve2d(image, kernel)`, qua part_a_config.json. Bản tích chập được copy vào src/ để Bài 2 chạy độc lập; file gốc bên Hough giữ nguyên.

File nguồn khai báo **AI-written reference**. Vì vậy việc nối kỹ thuật không chứng minh đã đáp ứng quy định mã tự viết Phần A. Nhãn biểu đồ và metadata giữ rõ nguồn này.

Đã chuẩn bị scripts/part_a_config.json: module_file là đường dẫn tới file Python thật (tương đối với gốc dự án hoặc tuyệt đối), function là tên hàm, kwargs là tham số bổ sung. Adapter yêu cầu hàm nhận (img, kernel), trả mảng cùng kích thước, padding 0, không tự chuẩn hóa kernel. Nếu chữ ký hàm khác, cần wrapper đúng giao diện. Sau khi có file, đặt cấu hình và chạy lại; notebook kiểm tra kết quả với ảnh tích phân trước khi đo. Khi file được nối, environment.json ghi part_a_connected=true; part_a_self_written_verified=false vì nguồn vẫn khai báo AI. Nếu bỏ cấu hình, benchmark chuyển sang bản dự phòng có nhãn rõ ràng.

Phần hàm cài đặt có AI hỗ trợ đã được khai báo. PDF yêu cầu tự viết phần cài đặt; giữ nguyên khai báo nguồn. Thí nghiệm có prompt ngay trên các ô mã.

Đồng bộ số liệu: ô benchmark và runner gọi `scripts/sync_results.py`. Chạy riêng `py -3 scripts/sync_results.py` từ gốc dự án để cập nhật báo cáo Markdown/HTML theo CSV hiện tại mà không đo lại. HTML lấy bảng và biểu đồ benchmark từ các file đã lưu; các phần khác lấy đầu ra notebook đã lưu, nên sau khi chạy trong VS Code hãy lưu notebook rồi chạy lệnh đồng bộ để xuất đầy đủ các phần vừa thay đổi.

Ba biểu đồ trong `results/adaptive_threshold/` được tạo từ cùng `timing.csv`: `runtime_comparison.png` có hai thang tuyến tính/log, `speedup_comparison.png` dùng tỉ số thời gian 2D/thời gian phương pháp, `timing_log.png` giữ biểu đồ log theo đề. Tăng tốc dưới 1 nghĩa là chậm hơn 2D, không đổi đơn vị thời gian. Tự cập nhật khi ô cuối gọi đồng bộ; không cần đo lại để xuất biểu đồ.


Câu hỏi3.4 đã có phần riêng cuối notebook: ba box/Gaussian/Canny NumPy; xem `../results/adaptive_threshold/box_gaussian_analysis.md`. Tự triển khai thuật toán bằng NumPy, có AI hỗ trợ viết/sửa mã; người dùng xác nhận **chưa chỉnh sửa**. Đây không phải lời xác nhận mã do sinh viên tự viết. Giữ nguyên lịch sử khai báo AI; điều kiện nguồn mã của PDF5.1 cần được giảng viên chấp nhận riêng.
