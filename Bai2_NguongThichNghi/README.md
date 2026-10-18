# Bài 2 — Ngưỡng thích nghi bằng ảnh tích phân

## Tệp chính

| Nội dung | Vị trí |
|---|---|
| Thí nghiệm, hình và nhận xét | [Notebook](Bai2_NguongThichNghi.ipynb), [HTML đã lưu](results/adaptive_threshold/experiments.html) |
| Ảnh tích phân, tổng vùng, mean/std | `src/integral_image.py` |
| Bradley–Roth và Sauvola | `src/adaptive_threshold.py` |
| Tích chập NumPy của nhóm | `src/convolve2d_numpy.py`, cấu hình `scripts/part_a_config.json` |
| So sánh cách tính trung bình | `src/baseline.py`, ô benchmark trong notebook |
| Ba box/Gaussian/Canny | `src/box_gaussian_experiment.py`, [phân tích kết quả](results/adaptive_threshold/box_gaussian_analysis.md) |
| Ảnh đầu vào, biến thể và nguồn | [data/README.md](data/README.md), `data/derived_images.json` |
| Số liệu và hình đầu ra | `results/adaptive_threshold/` |
| Báo cáo | [Markdown](report/report_template.md), [Word](report/Bao_Cao_Local_Statistics_CapNhat.docx), [Excel](report/Bao_Cao_Thuc_Nghiem_Moi.xlsx) |
| Kiểm chứng và demo | `tests/`, `pytest.ini`, `main.py` |

## Chạy

Tại thư mục `Bai2_NguongThichNghi`, dùng môi trường Python có các thư viện trong `requirements.txt`:

```powershell
python -m pip install -r requirements.txt
python scripts/run_experiments.py
python -m pytest -q -p no:cacheprovider
python main.py
```

Cũng có thể mở notebook, chọn kernel của môi trường đó rồi Restart Kernel → Run All. Không cần tải mạng hoặc import module từ thư mục Hough. Bản đã kiểm tra có 10 ô mã chạy hết và 79 kiểm tra đạt.

Runner chạy lại các ô, cập nhật notebook và kết quả; thời gian đo có thể thay đổi. `scripts/sync_results.py` đồng bộ bảng Markdown, biểu đồ và HTML từ CSV đã lưu, không đo lại. Word/Excel là bản xuất của lượt chạy đã kiểm tra; nếu đo lại, cần cập nhật các báo cáo này trước khi sử dụng số liệu mới. Công cụ xuất báo cáo riêng đã được lưu ngoài gói nộp.

## Đọc kết quả

- Ngưỡng thủ công, Otsu, Bradley và Sauvola dùng cùng ảnh; có quét radius và t/k, nét dày rỗng ruột, cửa sổ lớn và nền phẳng.
- `timing.csv` đo tích chập hộp 2D, hai lượt 1D và ảnh tích phân với r=1/2/4/8/16/32/64; `timing_log.png` có trục thời gian log. Biểu đồ `runtime_comparison.png` và `speedup_comparison.png` trong cùng thư mục được tạo từ CSV chính.
- `box_gaussian_*` gồm bốn CSV, metadata, ba hình và phân tích câu hỏi 3.4. Cùng pipeline Canny NumPy, chỉ thay bước làm mượt. Thiếu biên → recall 0 và sai số định vị không xác định, không thay bằng 0. Không suy ra ngưỡng sigma phổ quát.
- `background_roi_metrics.csv` chỉ đo ROI chắc chắn là nền; tỉ lệ pixel đen toàn ảnh không phải độ chính xác. Ảnh thật chưa có mặt nạ GT toàn ảnh.

`box_sum` dùng tọa độ gồm cả hai đầu mút. Cửa sổ bị cắt tại biên chia theo số pixel hợp lệ. Ép kiểu trước bình phương/tích lũy, kẹp phương sai không âm; đầu ra nhị phân uint8 0/255. Mã tích chập được copy cùng gói để bài chạy độc lập.

## Khai báo nguồn mã

Thuật toán được cài trực tiếp bằng NumPy, có AI viết/sửa; người dùng xác nhận chưa chỉnh sửa mã. Các ô notebook và nguồn giữ khai báo AI/prompt đã có. Điều kiện tự viết mã lõi ở mục 5.1 của đề chưa được đáp ứng. Nội dung này không xác nhận mã do sinh viên tự viết.
