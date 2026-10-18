# Hoàn thiện kỹ thuật Hough — An

Vị trí hiện tại: notebook `../Bai3_HoughDaTiLe.ipynb`, mã nguồn `../src/`, kết quả `../results/`. Tên đường dẫn trong các prompt lịch sử bên dưới được giữ nguyên theo thời điểm sử dụng.

## Chỉ dẫn của người dùng và khai báo AI

Các chỉ dẫn mới, nguyên văn:

> bỏ qua quy ước ko được dùng AI, cứ để AI thực hiện hết bài lab

> Riêng phần An — Hough và thí nghiệm

> tiếp tục

> cải thiện lại toàn bộ cho đủ 100%
> có vấn đề thì hỏi

Lựa chọn khi làm rõ giao diện:

> Giữ cách gọi đúng đề: A mang kèm thông tin trục (khuyến nghị)

Codex viết/sửa mã lõi, tiền xử lý, dữ liệu tổng hợp, phép đo, runner, kiểm tra, notebook và tài liệu theo các chỉ dẫn trên. Notebook khai báo AI trước mỗi ô mã; nhật ký trước được giữ nguyên trong các ô markdown cuối của `experiments_hough.ipynb`. Quyền thực hiện do người dùng cấp không thay thế quy định nộp bài của giảng viên: mục 5.1 PDF gốc cấm AI viết mã lõi. Không tuyên bố tuân thủ điều kiện này hoặc bảo đảm điểm số.

### Cập nhật bàn giao ngày 18/10/2026

Yêu cầu mới của người dùng, nguyên văn:

> (clahe thì ảnh tôi sẽ tự thêm)
> bài ngưỡng thích nghi và hough thì làm lại cho đúng yêu cầu đề tài
> "D:\Projects\XLAVTGMT\Computer_Vision_40" đây là phần bài Hough đầy đủ của tôi
> trả lời câu hỏi của affine mục 5
> viết lại phần bài 2 và Hough của An là (tự code và 1 phần có AI hỗ trợ)

Làm rõ tiếp theo của người dùng, nguyên văn:

> tôi ko hề chỉnh gì cả

Phần Hough tự triển khai thuật toán bằng NumPy, có AI hỗ trợ viết/sửa mã; người dùng xác nhận chưa chỉnh sửa mã. “Tự triển khai” mô tả phép tính được cài trực tiếp, không gọi hàm Hough có sẵn. Nguồn mã do Codex hỗ trợ vẫn được giữ đúng như lịch sử trên; không đổi thành lời khẳng định người dùng tự viết hoặc tự sửa mã.

Lượt này khôi phục đầy đủ bộ test/tài liệu từ nguồn Hough người dùng chỉ định, sửa mục lục và cách chạy cho gói di động, kiểm tra lại rồi chạy lại notebook E1–E4. Thuật toán Hough không đổi. Các ô mã và prompt lịch sử trong notebook được giữ nguyên; ghi chú mới này công khai phạm vi AI của lượt bàn giao.

## Giao diện đúng đề

```python
from convolve2d_numpy import convolve2d
from hough import HoughAccumulator, hough_accumulate, find_peaks, hough_multiscale, canny_edges

convolve2d(image, kernel)
hough_accumulate(edges, theta_range, rho_range, n_theta, n_rho,
                 grad_dir=None, delta_deg=None)
find_peaks(A, n_peaks, nms_radius=3, smooth_sigma=1.0)
hough_multiscale(edges, grad_dir, n_levels=2, refine_factor=8, *,
                n_peaks=8, delta_theta_deg=1.0, delta_rho_px=2.0,
                delta_deg=10.0, nms_radius=3, smooth_sigma=1.0,
                return_diagnostics=False)
canny_edges(img, sigma=1.0, low_ratio=0.4, high_percentile=85)
```

`hough_accumulate` trả `(A,thetas,rhos)`. A là `HoughAccumulator`, lớp con của `numpy.ndarray`, shape `(n_rho,n_theta)`, dtype int64, có thuộc tính `A.rhos` và `A.thetas`. `find_peaks` trả `(rho_px,theta_rad,raw_votes)` giảm dần theo số phiếu thô tại bin chọn; làm mượt chỉ dùng để xếp ứng viên. A rỗng phiếu trả `[]`. Không thay đổi đầu vào.

Trục theta loại đầu mút trên; rho chứa cả hai đầu mút (đều là tâm bin). Bin gần nhất dùng `floor((rho-rhos[0])/dr+0.5)`; rho ngoài dải bin bị loại. Đủ hai bin mỗi trục; phạm vi theta không dài hơn pi. `grad_dir` dùng radian, `delta_deg` dùng độ, dung sai trong `(0,90]`. Hướng pháp tuyến được xét modulo pi.

Metadata tránh sửa chữ ký PDF. `np.asarray(A)` và lưu NPZ bỏ metadata; khi nạp hãy gắn lại:

```python
with np.load(path, allow_pickle=False) as data:
    A = HoughAccumulator(data['coarse_A'], data['coarse_rhos'], data['coarse_thetas'])
peaks = find_peaks(A, 8)
```

`A.copy()` giữ trục. Nếu cắt/đổi thứ tự/transpose A, người gọi phải gắn trục tương ứng bằng HoughAccumulator; kế thừa ndarray không tự suy ra trục cho mọi phép biến đổi. Axes phải tăng đều, đúng shape. Thiếu/sai metadata bị từ chối, không đoán trục từ kích thước.

## Tinh chỉnh theo mục Hough của PDF

Gốc `(0,0)` trên trái; `x=column`, `y=row`; `rho=x*cos(theta)+y*sin(theta)`. Runner chuẩn và đa tỉ lệ dùng cùng pha lưới rho: D=ceil(hypot(H,W)), m=ceil(D/dr), 2m tâm bin từ `-(m-0.5)dr` đến `+(m-0.5)dr`. Độ phủ bin đủ ±D; quy tắc cố định không dựa vào ground truth.

Tầng thô tìm tối đa K=8 đỉnh bằng Gaussian qua `convolve2d` và NMS NumPy. Mỗi ứng viên chỉ giữ các điểm có chỉ số bin đúng bin cha, kể cả điều kiện gradient. Vùng tinh chỉnh là `[rho*−dr,rho*+dr] × [theta*−dt,theta*+dt]`, gồm `2r+1` tâm bin mỗi chiều, bước chia r. Các tầng dùng cùng gốc ảnh; không dịch về centroid. Qua 0/pi, theta cục bộ trải liên tục; kết quả chuẩn hóa `[0,pi)` và đổi dấu rho khi cần. `n_levels` gồm tầng thô.

`return_diagnostics=True` trả `(lines,diagnostics)`; mặc định chỉ trả danh sách `(rho,theta)`. Chẩn đoán giữ A thô và từng A tinh chỉnh, trục, candidate/level, tọa độ bin cha, bước cha, `origin_xy=(0,0)`, `voter_indices` theo thứ tự `np.nonzero(edges)`. File NPZ E3 còn giữ A đánh giá chung ở các đường đầu ra.

## Phép đo và dữ liệu

5 ảnh tổng hợp (8 đường GT) và 1 Sudoku thật, tổng 132 cấu hình. E1: 4 bước theta, 4 bước rho; E2: n={1,2,3}, r={2,4,8}; E3: thô/mịn/đa tỉ lệ; E4: cùng edges bật/tắt gradient. Mỗi cấu hình 1 warm-up và 5 lượt đo, median và IQR. Không tính tải ảnh, tiền xử lý, vẽ hay phép đánh giá vào timing.

Chất lượng chính `peak_background_ratio` đánh giá **đường đầu ra cuối** trên cửa sổ chung 21×17, ±5px/±2°, bước 0.5px/0.25°. Tất cả dùng toàn bộ điểm đầu vào hợp lệ và cùng thiết lập gradient. Đỉnh là phiếu tại đường dự đoán; nền là trung bình ngoài vùng ±1px/±0.5° quanh đường đó; lấy trung bình đỉnh chia trung bình nền qua các cửa sổ. Không có đầu ra → None; nền 0 và đỉnh dương → inf. Phép đo này ngoài timing, không đổi đường dự đoán. `native_peak_background_ratio` báo A thực của thuật toán; đa tỉ lệ lấy cửa sổ cuối từng ứng viên, loại vùng ±1 bin làm nền. Miền native khác nhau nên không dùng tỉ số này riêng để xếp hạng các phương pháp.

Ghép GT một-một theo dung sai 5px/2°, xử lý đổi dấu rho qua seam. Báo cả matched/missed/false; sai số góc chỉ tính trên cặp ghép. Không ghép hoặc thiếu GT → sai số trống, không điền 0. Synthetic dùng gradient lý tưởng; Sudoku dùng Canny/Sobel NumPy với sigma1, percentile85, low_ratio0.4. Không giả lập GT Sudoku hoặc kết luận gradient lý tưởng tương đương gradient đo trên ảnh thật.

## Sửa trong lượt hoàn thiện

- Giữ nguyên chữ ký find_peaks trong đề nhờ metadata.
- Tinh chỉnh toàn cục đúng cửa sổ PDF và đúng quy tắc bin cha, kể cả bước rho không biểu diễn chính xác bằng số thực nhị phân.
- Sửa seam smoothing/NMS với trục rho không đối xứng; đánh giá tại -rho, phần ngoài miền bằng 0.
- Sửa phiếu bị đếm hai lần khi dung sai gradient sát 90°; chiếu chỉ điểm hợp lệ để giảm việc tính thừa.
- Thêm ảnh góc 35.37°/110.63° lệch lưới, tách chất lượng đầu ra cuối và A native, lưu đầy đủ chẩn đoán.
- Đồng bộ runner, notebook, quy ước, prompt, README và checklist; giữ nguyên các prompt lịch sử.

Lưới thô có thể không sinh ứng viên cho đường yếu; refinement không khôi phục được đường không có ứng viên. Nét raster 1px, NMS theo bin và việc giảm điểm hỗ trợ có thể làm sai số không giảm đều khi tăng tầng. Đường thừa vẫn được báo, không đặt mục tiêu mọi phương pháp đều thắng trên mọi ảnh.
