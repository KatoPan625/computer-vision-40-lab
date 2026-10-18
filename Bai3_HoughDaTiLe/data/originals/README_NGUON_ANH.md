# Ảnh nguồn cho bài Hough

Giữ bản gốc `sudoku.png` để tái tạo `data/hough_real.png`. Ngày tải ghi nhận: 12/10/2026.

| Tệp | W × H | Chế độ | Nguồn |
| --- | --- | --- | --- |
| sudoku.png | 558 × 563 | RGB | [OpenCV sudoku sample](https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/sudoku.png) |

SHA-256: `3cd9ab173f7178c0a16bba9f867062b58b5d60918d5aeb8ced85cba0b24c353a`.

Bản gốc không resize, crop hoặc chuyển xám. Phần chuẩn bị tạo bản xám riêng trong `data/`; runner tạo edges/gradient bằng Canny/Sobel NumPy với cấu hình ghi trong `data/README.md` và manifest. Đây là tiền xử lý có AI hỗ trợ theo chỉ dẫn người dùng. Ảnh này không có ground truth góc chính xác. Giấy phép riêng của ảnh chưa được xác minh thêm.

Gói Hough chỉ kèm `sudoku.png`. Các ảnh phục vụ phần CLAHE/ngưỡng được quản lý trong phần bài tương ứng.
