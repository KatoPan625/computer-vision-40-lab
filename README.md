# Computer Vision 40 — Nhóm K

## Mở bài theo thứ tự

| Bài | Notebook chính | Hướng dẫn |
|---|---|---|
| 1. CLAHE | [Bai1_CLAHE.ipynb](Bai1_CLAHE/Bai1_CLAHE.ipynb) | [README](Bai1_CLAHE/README.md) |
| 2. Ngưỡng thích nghi | [Bai2_NguongThichNghi.ipynb](Bai2_NguongThichNghi/Bai2_NguongThichNghi.ipynb) | [README](Bai2_NguongThichNghi/README.md) |
| 3. Hough đa tỉ lệ — An | [Bai3_HoughDaTiLe.ipynb](Bai3_HoughDaTiLe/Bai3_HoughDaTiLe.ipynb) | [README](Bai3_HoughDaTiLe/README.md) |
| Câu hỏi tổng hợp | [Affine — mục 5](CAU_TRA_LOI_AFFINE_MUC_5.md) | Cũng có ở cuối notebook Bài 2 và Bài 3 |

```text
NhomK-ThiGiacMayTinh/
├── README.md
├── CAU_TRA_LOI_AFFINE_MUC_5.md
├── Bai1_CLAHE/
│   ├── Bai1_CLAHE.ipynb       # mã cài đặt và thí nghiệm trong notebook
│   ├── data/                 # ảnh đầu vào và hướng dẫn bổ sung
│   ├── results/              # hình thí nghiệm đã lưu
│   ├── requirements.txt
│   └── README.md
├── Bai2_NguongThichNghi/
│   ├── Bai2_NguongThichNghi.ipynb
│   ├── src/                  # thuật toán và hỗ trợ thí nghiệm
│   ├── scripts/              # chạy notebook, đồng bộ kết quả và cấu hình
│   ├── data/
│   ├── results/adaptive_threshold/
│   ├── report/               # Markdown, Word, Excel cập nhật
│   ├── tests/
│   └── README.md             # kèm requirements, pytest.ini và demo main.py
└── Bai3_HoughDaTiLe/
    ├── Bai3_HoughDaTiLe.ipynb
    ├── src/                  # Hough, tích chập, thí nghiệm và runner
    ├── data/originals/       # ảnh gốc; data/ còn có GT, ảnh và edges
    ├── results/              # hình, CSV, JSON và accumulator NPZ
    ├── report/               # kết quả, API và khai báo AI
    ├── tests/
    └── README.md             # kèm requirements, lock, pytest.ini và launcher
```

Mở notebook từ thư mục của bài tương ứng, chọn môi trường có requirements rồi Restart Kernel → Run All. Mỗi bài dùng đường dẫn tương đối và chạy độc lập. Chạy lại sẽ cập nhật kết quả; không chạy hai lượt trong cùng thư mục cùng lúc. Các output đã lưu và báo cáo được giữ từ lượt thí nghiệm đã kiểm tra.

Bài 2 có 79 kiểm tra, Hough có 23 kiểm tra và 132 cấu hình. CLAHE hiện thiếu ảnh đầu vào `data/camera.png`, `data/moon.png`; cần bổ sung và chạy lại trước khi nộp. Không đưa bản sao lưu/cache vào gói nộp.

## Khai báo AI

Bài 2 và Hough triển khai trực tiếp bằng NumPy, có AI viết/sửa mã lõi, thí nghiệm và tài liệu; người dùng xác nhận chưa chỉnh sửa mã. Giữ nguyên lịch sử prompt và khai báo trong notebook/file nguồn. Điều kiện mục 5.1 cấm AI viết/sửa mã lõi chưa được đáp ứng. Không suy đoán nguồn mã của thành viên CLAHE. Lượt sắp xếp thư mục chỉ đổi vị trí và đường dẫn, không đổi thuật toán.

## Ghi chú vấn đáp riêng của An

- [PDF một trang A4 để in](docs/van_dap_an/GhiChu_VanDap_An_Hough_A4.pdf)
- [Word để chỉnh sửa](docs/van_dap_an/GhiChu_VanDap_An_Hough_A4.docx)

Tài liệu này dùng ôn và tra cứu Hough khi vấn đáp. Mã nguồn, dữ liệu và kết quả của cả ba bài nằm trong các thư mục bài ở trên. Ảnh CLAHE còn thiếu được ghi trong hướng dẫn Bài 1; không thay ảnh kết quả thành ảnh đầu vào.
