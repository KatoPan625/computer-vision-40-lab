# Kết quả Hough E1–E4

- `hough_metrics.csv`:132 cấu hình, config_id duy nhất, status completed,5 mẫu timing/config.
- `hough_plan.csv`:cấu hình yêu cầu và trạng thái; CSV metric lưu cả bước/bin thực tế.
- `hough_detections.json`:đường cuối và cặp ghép GT từng cấu hình.
- `hough_environment.json`:phiên bản/máy và phạm vi timing.
- `hough_run_status.json`:trạng thái, danh sách hình, khai báo AI/gốc refinement.
- `*_diagnostics.npz`:A/trục native và output common windows của ba phương pháp E3.
- `*_E1_theta.png`, `*_E1_rho.png`:A và overlay cùng thang trong mỗi nhóm.
- `*_E2.png`:sai số/thời gian/bỏ sót theo n với r=2,4,8.
- `*_E3.png`:A global (coarse của đa tỉ lệ) và đường đầu ra cuối, nhãn stage rõ.
- `*_refinement.png`:Ví dụ A refinement thực (ứng viên0,tầng1), rho toàn cục.
- `*_E3_output_quality.png`:common window tại đường đầu ra đầu tiên, cùng thang màu.
- `*_E4.png`:gradient on/off cùng edges; hình overlay xanh GT, đỏ phát hiện.

Mỗi ảnh22 cấu hình: E1theta4 + E1rho4 + E2=9 + E3=3 + E4=2. 5 synthetic và1 thật →132. Cấu hình chung K8,sigma1,NMS3bin; E1 gradient tắt, E2/E3 gradient bật delta10° cho mọi phương pháp. E4 so sánh tắt/bật trên cùng edges, bật dùng delta10° và gradient lý tưởng (synthetic) hoặc Sobel (Sudoku). Đo Hough+tìm đỉnh 1 warm-up+5 lượt, median và IQR; tiền xử lý, metric, vẽ ngoài timing. Multiscale diagnostics được tạo trong phép gọi đang đo và được tính vào runtime.

`peak_background_ratio` là chất lượng đầu ra cuối trên cùng cửa sổ diagnostic21×17,±5px/±2°,bước0.5px/0.25°. Bỏ phiếu toàn bộ edge hợp lệ theo cùng setting gradient; lấy phiếu ở bin đường dự đoán, nền trung bình ngoài ±1px/±0.5°. Ratio =mean(peak)/mean(background) qua các đường cuối. Không tối ưu lại đường khi đánh giá. Trường `accumulator_stage=output_common_local`, basis=`final_outputs_identical_diagnostic_windows`. Các đường thừa tham gia metric nên phải đọc cùng false_count/GT; tỉ số cao không tự đồng nghĩa chính xác hơn.

`native_peak_background_ratio` dùng A thuật toán thực; đa tỉ lệ lấy A cuối từng ứng viên, region loại nền±1bin; `native_accumulator_stage=refined_local_final`. Hough chuẩn dùng A global. Không so trực tiếp ratio native có miền nền khác nhau để kết luận thuật toán nào tốt hơn. `refined_local_pbr` giữ số đo local riêng; không lấy coarse thay final.

Nạp diagnostic NPZ: `coarse_A,coarse_rhos,coarse_thetas` cho global; `local_i_A/rhos/thetas` cùng level/candidate,origin_xy,parent_rho/theta/dr/dt,voter_indices cho refinement; `output_i_A/rhos/thetas/rho/theta` cho common evaluation. Dùng `HoughAccumulator(values,rhos,thetas)` để nạp metadata trước gọi find_peaks.

GT match một-một dung sai5px/2° qua seam. Góc chỉ tính cặp đã ghép; báo missed/false. Sudoku không có GT nên các cột GT để trống. Nền0 đỉnh>0 ghi inf; không có đầu ra hoặc không thể đo thì trống. Báo cáo kết luận tại `../report/HOUGH_RESULTS.md` lấy từ chính CSV lượt chạy.
