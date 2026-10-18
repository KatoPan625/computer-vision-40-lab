# Dữ liệu Bài 2

Các ảnh dưới đây đã có trong gói. Kích thước ghi H×W theo NumPy; không tải ảnh qua mạng khi chạy notebook.

| Ảnh | H×W | Vai trò |
|---|---:|---|
| [Sudoku có bóng](sample1_sudoku_shadow.png) | 563×558 | So sánh bốn ngưỡng trên ánh sáng không đều |
| [Tòa nhà](sample2_building_edges.jpg) | 600×868 | Biên và kết cấu bổ sung |
| [Messi](sample3_messi_contrast.jpg) | 342×548 | Ảnh tự nhiên bổ sung |
| [Viên kẹo](sample4_smarties_circles.png) | 356×413 | Nền rộng và các vật thể |
| [Khối hình](sample5_blox_shapes.jpg) | 256×256 | Ví dụ bổ sung |

Hai biến thể được tái tạo bằng notebook: [số6 nét dày](derived_sudoku_thick_digit.png), [viên kẹo có nhiễu](derived_smarties_flat_noise.png). Thao tác, tọa độ crop, seed và ROI nền ở [derived_images.json](derived_images.json). Ảnh gốc không bị sửa.

Thí nghiệm câu hỏi3.4 tạo hình bậc thang và dải12px bằng công thức trong `src/box_gaussian_experiment.py`, seed20261018. GT liên tục và cấu hình đầy đủ được lưu trong `results/adaptive_threshold/box_gaussian_environment.json`, không lấy đáp án từ Canny đầu ra.

Từ thư mục gốc Bài2 có thể chạy `py -3 main.py --image data/sample1_sudoku_shadow.png --radius 5` hoặc `py -3 scripts/run_experiments.py`.
