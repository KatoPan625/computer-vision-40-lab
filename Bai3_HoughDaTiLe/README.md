# Bài 3 — Hough đa tỉ lệ — An

## Mở để xem và vấn đáp

1. [Bai3_HoughDaTiLe.ipynb](Bai3_HoughDaTiLe.ipynb): dữ liệu, E1–E4, hình và nhận xét; có output đã lưu.
2. [src/hough.py](src/hough.py), [src/convolve2d_numpy.py](src/convolve2d_numpy.py): bỏ phiếu, tìm đỉnh, refinement, tiền xử lý và tích chập NumPy.
3. [src/hough_experiments.py](src/hough_experiments.py), [src/run_hough.py](src/run_hough.py): tạo GT, ghép đường, phép đo và chạy thí nghiệm.
4. [Báo cáo kết quả](report/HOUGH_RESULTS.md), [API/quy ước/khai báo AI](report/HOUGH_AI_COMPLETION.md).
5. [Nguồn và GT](data/README.md), [ý nghĩa kết quả](results/README.md), [bộ test](tests/).

## Cấu trúc

| Vị trí | Nội dung |
|---|---|
| `Bai3_HoughDaTiLe.ipynb` | Notebook chính |
| `src/` | Bốn module Python; `run_hough.py` là runner |
| `data/` | 5 ảnh tổng hợp/8 đường GT, ảnh thật, edges, gradient, manifest |
| `data/originals/` | Sudoku gốc và thông tin nguồn để tái tạo ảnh thật |
| `results/` | 132 dòng số liệu, đường phát hiện, hình và accumulator chẩn đoán |
| `report/` | Báo cáo số liệu, đặc tả API và lịch sử AI |
| `tests/`, `pytest.ini` | 23 kiểm tra; pytest thêm `src/` vào đường dẫn import |
| `requirements.txt`, `requirements-lock.txt` | Thư viện và snapshot Windows/Python 3.13 |
| `start-jupyter.cmd` | Mở Jupyter bằng môi trường cục bộ hoặc Python của terminal |

## Chạy lại

Mở terminal ngay tại `Bai3_HoughDaTiLe`. Không cần tải ảnh qua mạng.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.\.venv\Scripts\python.exe -m ipykernel install --user --name nhom-k-hough --display-name "Nhom K - Hough"
.\.venv\Scripts\python.exe -m jupyterlab
```

Chọn kernel Nhom K - Hough rồi Restart Kernel → Run All. Notebook nối đường dẫn `src/` trước khi import. Chạy bằng terminal:

```powershell
python src/run_hough.py
python -m pytest -q -p no:cacheprovider
python src/convolve2d_numpy.py
python -m ruff check src tests
```

Runner ghi kết quả vào `results/`, báo cáo vào `report/HOUGH_RESULTS.md`. Không chạy hai lượt cùng lúc. Chạy lại sẽ đo lại thời gian; các output hiện có được giữ từ lượt đã kiểm tra.

## Thí nghiệm và giới hạn

E1 quét theta 0.25/0.5/1/2 độ và rho 0.5/1/2/4px (48 cấu hình). E2 quét n=1/2/3, r=2/4/8 (54). E3 so thô/mịn/đa tỉ lệ (18). E4 bật/tắt gradient cùng edges (12). Mỗi cấu hình một warm-up và năm mẫu thời gian. Có đường gần 0/179 độ, đoạn dài/ngắn và ảnh thật.

E1 tắt gradient; E2/E3 dùng cùng delta 10 độ; E4 đổi riêng trạng thái gradient. Sai số góc chỉ đo trên cặp ghép GT, phải đọc cùng số bỏ sót/thừa. PBR trên cửa sổ chung dùng so đầu ra; miền A native khác nhau nên không xếp hạng chỉ bằng native PBR. Sudoku thiếu GT đường nên không điền độ chính xác giả. Các đường thừa vẫn được báo đầy đủ.

## Nguồn mã

Codex có viết/sửa mã lõi, tiền xử lý, thí nghiệm và tài liệu; người dùng xác nhận chưa chỉnh sửa mã. Cài trực tiếp bằng NumPy không đồng nghĩa sinh viên tự viết. Giữ lịch sử prompt trong notebook và báo cáo API; điều kiện cấm AI viết mã lõi ở mục 5.1 chưa được đáp ứng. Lượt sắp xếp thư mục chỉ đổi đường dẫn; không đổi thuật toán.
