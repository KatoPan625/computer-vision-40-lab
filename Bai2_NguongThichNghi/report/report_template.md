# Báo Cáo Kỹ Thuật 2: Ảnh Tích Phân, Thống Kê Cục Bộ và Ngưỡng Thích Nghi

## 1. Giới thiệu bài toán
Trong thị giác máy tính và xử lý ảnh số, việc tính toán các đặc trưng thống kê cục bộ như giá trị trung bình (local mean) và độ lệch chuẩn (local standard deviation) là một thao tác cơ bản nhưng tốn kém về mặt tính toán. Các ứng dụng tiêu biểu bao gồm:
- Phân ngưỡng thích nghi: Bradley–Roth dùng trung bình cục bộ; Sauvola dùng cả trung bình và độ lệch chuẩn cục bộ.
- Tăng cường độ tương phản cục bộ (Local Contrast Normalization).
- Phát hiện biên, lọc giảm nhiễu cục bộ và trích xuất đặc trưng thị giác (Viola-Jones Face Detector).

Nếu sử dụng phương pháp tính trực tiếp (Naive) bằng cách trượt cửa sổ kích thước $K \times K$ qua từng pixel của ảnh kích thước $H \times W$, độ phức tạp tính toán sẽ phụ thuộc vào kích thước cửa sổ: $\mathcal{O}(H \times W \times K^2)$. Khi kích thước lân cận tăng lên, chi phí tính toán tăng bậc hai, gây tắc nghẽn hiệu năng nghiêm trọng. Thuật toán **Ảnh tích phân (Integral Image / Summed-Area Table)** giải quyết bài toán này bằng cách tiền xử lý ma trận tích lũy với độ phức tạp $\mathcal{O}(H \times W)$, sau đó tính tổng bất kỳ vùng chữ nhật nào chỉ với $\mathcal{O}(1)$.

---

## 2. Cơ sở lý thuyết ảnh tích phân
Ảnh tích phân $S$ của một ảnh xám 2D $I$ kích thước $H \times W$ được định nghĩa với quy ước mở rộng kích thước $(H+1) \times (W+1)$:
- Hàng 0 và Cột 0 được gán bằng 0: $S[0, x] = 0$ và $S[y, 0] = 0$.
- Giá trị tại vị trí $S[y, x]$ biểu diễn tổng tích lũy của tất cả các pixel nằm ở góc trên-bên trái:
$$S[y, x] = \sum_{i=0}^{y-1} \sum_{j=0}^{x-1} I[i, j]$$

### Công thức truy hồi tính toán:
$$S[y, x] = I[y-1, x-1] + S[y-1, x] + S[y, x-1] - S[y-1, x-1]$$
Trong cài đặt tối ưu hóa vector trên NumPy, ma trận $S$ được tính thông qua 2 lượt tích lũy liên tiếp dọc theo hàng và cột:
$$S[1:, 1:] = \text{cumsum}(\text{cumsum}(I, \text{axis}=0), \text{axis}=1)$$

---

## 3. Công thức tính tổng vùng chữ nhật
Với một vùng chữ nhật trên ảnh gốc giới hạn bởi góc trên-trái $(y_1, x_1)$ và góc dưới-phải $(y_2, x_2)$ (tính cả hai đầu mút, $y_1 \le y_2, x_1 \le x_2$):
$$\text{Sum}(y_1, x_1, y_2, x_2) = S[y_2 + 1, x_2 + 1] - S[y_1, x_2 + 1] - S[y_2 + 1, x_1] + S[y_1, x_1]$$

Nhờ hàng và cột 0 đệm sẵn giá trị 0, công thức trên áp dụng đồng nhất cho mọi vùng chữ nhật (kể cả khi $y_1 = 0$ hoặc $x_1 = 0$) mà không cần câu lệnh rẽ nhánh điều kiện `if/else`.

---

## 4. Công thức mean và std cục bộ
Để tính giá trị trung bình $\mu(y, x)$ và độ lệch chuẩn $\sigma(y, x)$ trong bán kính lân cận `radius` $R$:
1. Xác định vùng cửa sổ hợp lệ sau khi cắt tại biên ảnh:
   $$r_1 = \max(0, y - R), \quad r_2 = \min(H - 1, y + R)$$
   $$c_1 = \max(0, x - R), \quad c_2 = \min(W - 1, x + R)$$
2. Số lượng pixel thực tế trong cửa sổ:
   $$N(y, x) = (r_2 - r_1 + 1) \times (c_2 - c_1 + 1)$$
3. Sử dụng hai ảnh tích phân:
   - $S_1$ tạo từ ảnh gốc $I$
   - $S_2$ tạo từ ảnh bình phương $I^2$
4. Tính toán kỳ vọng:
   $$\mathbb{E}[X] = \frac{\text{Sum}(S_1, r_1, c_1, r_2, c_2)}{N}$$
   $$\mathbb{E}[X^2] = \frac{\text{Sum}(S_2, r_1, c_1, r_2, c_2)}{N}$$
5. Phương sai tổng thể (Population Variance) và Độ lệch chuẩn:
   $$\text{Var} = \max\left(0.0, \, \mathbb{E}[X^2] - (\mathbb{E}[X])^2\right)$$
   $$\sigma = \sqrt{\text{Var}}$$
   *(Chặn dưới tại 0.0 để tránh lấy căn của phương sai âm nhỏ do sai số làm tròn; thao tác này không khôi phục độ chính xác đã mất do phép trừ hai số gần nhau.)*

---


### 4.1. Bradley–Roth

Với trung bình cục bộ $\mu(y,x)$ và tham số $t$, ngưỡng tại mỗi điểm ảnh là:

$$T_B(y,x)=\mu(y,x)(1-t).$$

Tăng $t$ làm giảm ngưỡng, nên ít điểm ảnh được phân loại là nét tối hơn. Điều này có thể giảm nhiễu nền nhưng cũng làm mất nét mờ. Bán kính cửa sổ quyết định vùng dùng để tính $\mu$.

### 4.2. Sauvola

Với ảnh xám `uint8`, cài đặt dùng hằng số $R_s=128$:

$$T_S(y,x)=\mu(y,x)\left[1+k\left(\frac{\sigma(y,x)}{R_s}-1\right)\right].$$

$R_s$ là hằng số chuẩn hóa độ lệch chuẩn, khác với bán kính cửa sổ. Khi nền gần phẳng, $\sigma$ nhỏ, ngưỡng tiến gần $\mu(1-k)$, giúp hạn chế nhiễu nền bị nhận thành nét. Ở vùng có tương phản mạnh, ngưỡng thay đổi theo cả $\mu$ và $\sigma$; kết quả vẫn phụ thuộc ảnh và tham số.

### 4.3. Quy ước đầu ra và kiểu dữ liệu

Cả hai phương pháp trả ảnh nhị phân kích thước $(H,W)$, kiểu `uint8`:

$$B(y,x)=\begin{cases}0,& I(y,x)<T(y,x),\\255,& I(y,x)\ge T(y,x).\end{cases}$$

Giá trị bằng ngưỡng được xếp vào nền trắng. Ví dụ, với $\mu=100$, $\sigma=0$, $t=0.15$, $k=0.34$: Bradley có ngưỡng 85, Sauvola có ngưỡng 66; điểm ảnh 75 lần lượt cho kết quả 0 và 255.

Ảnh tích phân nguyên sử dụng `int64`. Trong thống kê cục bộ, ảnh được chuyển sang `float64` trước khi bình phương để tránh phép nhân tràn ngay trên `uint8`. Cửa sổ được cắt tại biên và chia cho số pixel thực tế, không mặc định chia cho $(2r+1)^2$ ở mọi vị trí.

---

## 5. Phân tích độ phức tạp

Bộ kết quả chính so sánh tích chập 2D trực tiếp, hai lượt tích chập 1D và ảnh tích phân, với K=2r+1.

| Phương pháp | Tổng thời gian lý thuyết |
|---|---|
| Tích chập 2D trực tiếp | O(HW K²) |
| Hai lượt 1D | O(HW K) |
| Ảnh tích phân, gồm dựng bảng | O(HW) |

Chi phí của cách trực tiếp tăng theo bình phương kích thước cửa sổ, không phải hàm mũ. Đây là độ phức tạp lý thuyết; thời gian thực tế còn chịu ảnh hưởng của chi phí gọi hàm và bộ nhớ. OpenCV boxFilter là đối chiếu bổ sung, không thay cho hai lượt tích chập 1D trong bộ chính.

---

## 6. Thiết kế kiểm thử

Bộ kiểm thử `pytest` gồm 79 trường hợp. Các nhóm chính:

- **Ảnh tích phân:** đối chiếu ma trận nhỏ có giá trị biết trước; kiểm tra kích thước `(H+1,W+1)`, hàng/cột đệm bằng 0 và kiểu dữ liệu.
- **Tổng vùng:** kiểm tra vùng một pixel, toàn ảnh, góc, cạnh và giữa ảnh. Kiểm thử bổ sung trong `tests/test_box_sum_vectorized.py` đối chiếu nhiều hình chữ nhật cùng lúc với tổng trực tiếp, kiểm tra broadcasting, lô tọa độ rỗng và tọa độ không hợp lệ.
- **Thống kê cục bộ:** đối chiếu từng cửa sổ với cách tính trực tiếp và `numpy.std(ddof=0)`; xét `radius=0`, ảnh một pixel, ảnh hằng và bán kính lớn hơn ảnh. Phương sai phải không âm trước khi lấy căn.
- **Ngưỡng thích nghi:** `tests/test_adaptive_threshold.py` dùng kết quả tham chiếu tính trực tiếp trên từng cửa sổ cho cả Bradley và Sauvola với nhiều bán kính/tham số. Kiểm tra kích thước, kiểu `uint8`, các giá trị 0/255, không sửa ảnh đầu vào và quy ước khi bằng ngưỡng.
- **Tràn số và ngoại lệ:** ảnh sáng hằng 320×320 có tổng bình phương vượt giới hạn `int32` vẫn phải cho trung bình 255, độ lệch chuẩn 0. Kiểm tra ảnh rỗng, sai số chiều/kiểu ảnh, bán kính và tham số không hợp lệ.
- **Đối chiếu bộ bổ sung:** so sánh trung bình trực tiếp, `cv2.boxFilter` và ảnh tích phân trên cùng dữ liệu với cùng quy tắc xử lý biên. Đây là kiểm thử bổ sung, không thay cho bộ benchmark ba phương pháp chính.

Chạy từ thư mục gốc của Bài 2:

```powershell
py -3 -m pytest -q
```

Các kiểm thử trên xác nhận các trường hợp đã xét, không chứng minh đúng với mọi đầu vào hoặc thay thế việc kiểm tra trực quan thí nghiệm.

---

## 7. Môi trường và thiết lập benchmark chính

Nguồn duy nhất cho bảng dưới đây: `results/adaptive_threshold/timing.csv`. Metadata: `results/adaptive_threshold/environment.json`.

- Python 3.13.15, NumPy 2.5.4; nền tảng: Windows-11-10.0.26300-SP0.
- Ảnh sudoku trong data/, thu nhỏ 192×144; một lượt khởi động, ba lần đo lấy trung vị.
- Đo bằng perf_counter; so khớp đầu ra ba cách trước khi đo, cùng quy tắc cắt biên.
- Tính cả thời gian dựng ảnh tích phân, không tính đọc ảnh/vẽ hình.
- Tích chập 2D dùng `src/convolve2d_numpy.py`, bản copy giữ nguyên khai báo AI-written reference. Kết nối kỹ thuật đã hoàn tất; chưa xác nhận đáp ứng quy định mã tự viết.

## 8. Bảng kết quả thực nghiệm chính

| Radius | Cửa sổ | Tích chập 2D (ms) | Hai lượt 1D (ms) | Ảnh tích phân (ms) |
|---:|:---:|---:|---:|---:|
| 1 | 3×3 | 0.518 | 0.837 | 0.514 |
| 2 | 5×5 | 0.876 | 0.910 | 0.475 |
| 4 | 9×9 | 1.766 | 0.892 | 0.460 |
| 8 | 17×17 | 3.793 | 1.373 | 0.444 |
| 16 | 33×33 | 12.562 | 1.536 | 0.455 |
| 32 | 65×65 | 55.089 | 1.796 | 0.458 |
| 64 | 129×129 | 221.631 | 1.743 | 0.454 |

Bảng tự động đồng bộ từ `results/adaptive_threshold/timing.csv`, làm tròn 3 chữ số thập phân. Thời gian thay đổi giữa các lần chạy.

## 9. Biểu đồ và phân tích

Hai biểu đồ dưới đây dùng cùng dữ liệu với bảng ở mục 8:

![Thời gian chạy ba phương pháp trên trục tuyến tính và log](../results/adaptive_threshold/runtime_comparison.png)

![Hệ số tăng tốc so với tích chập 2D trực tiếp](../results/adaptive_threshold/speedup_comparison.png)

Hệ số tăng tốc được tính bằng thời gian tích chập 2D trực tiếp chia cho thời gian phương pháp đang xét, tại cùng bán kính. Giá trị lớn hơn 1 nghĩa là nhanh hơn phương pháp mốc; nhỏ hơn 1 nghĩa là chậm hơn. Hai lượt 1D có thể chậm hơn tích chập 2D ở cửa sổ nhỏ do chi phí gọi hàm, nên không kết luận phương pháp này luôn nhanh hơn.

Tích chập trực tiếp tăng rõ khi mở rộng cửa sổ; hai lượt 1D tăng nhẹ hơn. Đường ảnh tích phân gần ngang nhưng có dao động do thời gian đo ngắn và tải hệ thống. Chi phí trực tiếp tăng theo bình phương kích thước cửa sổ, không phải theo cấp số nhân. Chi phí O(1) mỗi truy vấn không có nghĩa thời gian thực tế tuyệt đối không đổi.

Có thể xem thêm [biểu đồ thời gian với thang log](../results/adaptive_threshold/timing_log.png). Tất cả số liệu chính được đọc từ CSV đã lưu, không ghép các lần đo khác nhau.

Các biểu đồ và CSV được nộp đều thuộc bộ thí nghiệm chính trong `results/adaptive_threshold/`. Bộ đối chiếu cũ đã được lưu ngoài gói nộp.

## 10. Thí nghiệm ngưỡng thích nghi

Notebook chính: [Bai2_NguongThichNghi.ipynb](../Bai2_NguongThichNghi.ipynb). Bản xem kết quả đã chạy: [experiments.html](../results/adaptive_threshold/experiments.html).

### 10.1. Dữ liệu và khả năng tái lập

Các ảnh đầu vào lấy từ `data/`: sudoku có bóng, tòa nhà, Messi, viên kẹo và các khối hình. Hai ảnh biến thể dùng cho minh họa bắt buộc được tạo từ ảnh có sẵn trong thư mục này; nguồn ảnh và tham số tạo được lưu tại [derived_images.json](../data/derived_images.json).

![Các ảnh đầu vào của thí nghiệm](../results/adaptive_threshold/input_images.png)

- `derived_sudoku_thick_digit.png`: cắt vùng `(210,85)–(255,125)` từ ảnh sudoku, phóng theo láng giềng gần nhất lên 270×240 rồi làm dày nét tối bằng bộ lọc cực tiểu kích thước 9.
- `derived_smarties_flat_noise.png`: giảm cường độ ảnh viên kẹo theo hệ số 0.72, thêm nhiễu Gaussian có độ lệch chuẩn 18, seed 2026 và giới hạn về miền 0–255.

Các ảnh biến thể giúp bộc lộ hiện tượng cụ thể; không coi chúng là bằng chứng chất lượng trên mọi ảnh thực tế.

### 10.2. Quét bán kính và tham số

Trên ảnh sudoku, thử năm bán kính `2, 8, 16, 64, max(H,W)`; với ảnh đang dùng, giá trị cuối là 563. Mỗi phương pháp có 15 tổ hợp: Bradley dùng `t = 0.05, 0.15, 0.25`; Sauvola dùng `k = 0.15, 0.34, 0.50`.

![Lưới Bradley–Roth với năm bán kính và ba giá trị t](../results/adaptive_threshold/bradley_parameter_grid.png)

![Lưới Sauvola với năm bán kính và ba giá trị k](../results/adaptive_threshold/sauvola_parameter_grid.png)

Cửa sổ quá nhỏ dễ bị chi phối bởi chính nét chữ hoặc biến thiên nhiễu, làm nét đứt hoặc rỗng. Cửa sổ quá lớn trộn vùng sáng và vùng tối; khi mọi cửa sổ bao trùm toàn ảnh, thống kê tại mọi pixel giống nhau và khả năng thích nghi theo vị trí mất đi.

Với ảnh sudoku gốc, khoảng bán kính 8–32 là điểm khởi đầu hợp lý để khảo sát thêm; đây không phải giá trị tối ưu đã được xác nhận bằng mặt nạ đáp án. Tăng `t` hoặc tăng `k` trong vùng có độ lệch chuẩn nhỏ có thể giảm nhiễu nền nhưng cũng làm mất nét mờ.

### 10.3. Minh họa nét dày bị rỗng khi cửa sổ quá nhỏ

![Bradley trên nét dày với nhiều bán kính và tham số](../results/adaptive_threshold/required_thick_digit_grid.png)

Lưới dùng bán kính `2, 4, 8, 16, 48` và ba giá trị `t`. Ở phần trong nét dày, cửa sổ nhỏ gần như chỉ chứa pixel tối: trung bình cục bộ thấp và ngưỡng Bradley còn thấp hơn trung bình, khiến một phần thân nét bị chuyển thành nền trắng. Tăng bán kính để cửa sổ chứa cả nền sáng giúp giữ phần trong nét. Bán kính 48 phù hợp hơn trong minh họa phóng lớn này; không áp trực tiếp con số đó cho ảnh gốc có kích thước nét khác.

### 10.4. So sánh bốn phương pháp và nhận xét theo vùng

So sánh trên cùng ảnh: ngưỡng thủ công 128, Otsu, Bradley (`radius=32`, `t=0.15`) và Sauvola (`radius=32`, `k=0.34`). Ngưỡng Otsu của ảnh sudoku trong lần chạy đã lưu là 97.

![So sánh bốn phương pháp trên sudoku có ánh sáng không đều](../results/adaptive_threshold/sample1_sudoku_shadow_four_methods.png)

![So sánh các vùng bóng, vùng sáng và đường kẻ mờ](../results/adaptive_threshold/sudoku_region_comparison.png)

| Vùng quan sát trên ảnh sudoku | Nhận xét từ kết quả đã lưu |
|---|---|
| Bóng ở phía trái dưới, ROI `(40,200)–(200,470)` | Ngưỡng toàn cục dễ chuyển nền tối thành mảng đen, làm khó phân biệt chữ và nền. Bradley và Sauvola giữ các chữ số rõ hơn nhờ dùng thống kê tại từng vị trí. |
| Vùng sáng phía phải trên, ROI `(290,90)–(480,220)` | Otsu và hai phương pháp thích nghi đều giữ được nhiều chữ số. Lợi ích của thích nghi ở vùng này ít nổi bật hơn vùng bóng; không kết luận mọi vùng đều cải thiện như nhau. |
| Đường kẻ mờ phía dưới, ROI `(200,390)–(480,520)` | Sauvola làm mất nhiều đường kẻ mờ hơn Bradley trong khi vẫn giữ được chữ số. Nếu cần giữ đường lưới, đây là hạn chế; nếu chỉ cần chữ số, việc giảm đường lưới có thể hữu ích. |

Các ảnh so sánh bổ sung: [tòa nhà](../results/adaptive_threshold/sample2_building_edges_four_methods.png), [Messi](../results/adaptive_threshold/sample3_messi_contrast_four_methods.png), [viên kẹo](../results/adaptive_threshold/sample4_smarties_circles_four_methods.png) và [khối hình](../results/adaptive_threshold/sample5_blox_shapes_four_methods.png). Với ảnh tự nhiên, ảnh nhị phân thể hiện tương phản cục bộ; không mặc định xem mọi pixel tối là đối tượng cần tách.

### 10.5. Minh họa nền phẳng rộng và phép đo ROI

![Bradley và Sauvola trên nền phẳng có nhiễu, kèm ROI phóng to](../results/adaptive_threshold/required_flat_background_roi.png)

Hai phương pháp dùng cùng bán kính 32; Bradley có `t=0.15`, Sauvola có `k=0.34`. Trong nền phẳng có nhiễu, Sauvola cho ít điểm đen rải rác hơn Bradley ở thiết lập này. Nguồn phép đo: [background_roi_metrics.csv](../results/adaptive_threshold/background_roi_metrics.csv).

ROI nền `(12,12)–(180,110)` dùng quy ước cắt ảnh Python: không gồm tọa độ phải và dưới, do đó có `(180−12)×(110−12)=16.464` pixel. Quy ước ROI này khác tọa độ tính cả hai đầu mút của `box_sum`.

| Phương pháp | Pixel nền trong ROI | Pixel bị phân thành đen | Tỉ lệ nhầm nền trong ROI |
|---|---:|---:|---:|
| Bradley | 16.464 | 1.055 | 6,4079% |
| Sauvola | 16.464 | 19 | 0,1154% |

Không suy ra tỉ lệ nhầm toàn ảnh khi chưa có mặt nạ đáp án; có thể đo riêng ROI chắc chắn là nền. Chỉ số trên chỉ đánh giá nhiễu nền tại ROI đã chọn, không đánh giá mức giữ nét hoặc chứng minh Sauvola tốt hơn trên toàn ảnh. Tỉ lệ pixel đen toàn ảnh không phải độ chính xác.

### 10.6. Ưu điểm và hạn chế

| Phương pháp | Ưu điểm | Hạn chế cần xét |
|---|---|---|
| Ngưỡng thủ công | Đơn giản, dễ giải thích và điều chỉnh. | Một ngưỡng khó phù hợp đồng thời vùng bóng và vùng sáng; phụ thuộc người chọn. |
| Otsu | Tự chọn ngưỡng từ histogram, không cần chọn thủ công. | Vẫn dùng một ngưỡng toàn ảnh, nên có thể mất hiệu quả khi ánh sáng không đều. |
| Bradley–Roth | Dùng trung bình cục bộ, giữ chữ tốt hơn ở vùng bóng trong ví dụ sudoku. | Nhạy với kích thước cửa sổ; có thể làm nét dày rỗng và nhận nhiễu nền thành nét. |
| Sauvola | Dùng thêm độ lệch chuẩn; giảm nhiễu ở ROI nền phẳng đã xét. | Có thể làm mất nét hoặc đường kẻ mờ; cần chọn bán kính và `k` theo mục tiêu. |

## 11. Giới hạn và cập nhật báo cáo

Thống kê dùng `float64` trước bình phương và chặn phương sai tại 0; `int64`/`float64` vẫn có giới hạn biểu diễn. Không khẳng định chống tràn hoặc loại bỏ sai số cho mọi đầu vào. Kiểm thử hiện tại gồm 79 trường hợp, bao gồm broadcasting `box_sum` và đối chiếu `adaptive_threshold` độc lập.

Để đồng bộ bảng thời gian, các biểu đồ chính và bản HTML từ kết quả đã lưu, chạy từ thư mục gốc Bài 2:

```powershell
py -3 scripts/sync_results.py
```

Lệnh đồng bộ không chạy lại benchmark. Chỉ khi chạy lại thí nghiệm đo thời gian thì CSV mới có thể thay đổi; môi trường ở mục 7 mô tả lần đo đã lưu, không mặc định là môi trường hiện tại.

Phần hàm cài đặt có AI hỗ trợ đã khai báo; yêu cầu tự viết của PDF vẫn cần được đáp ứng trước khi nộp.


## 12. Câu hỏi 3.4 — ba box filter và Gaussian trong Canny

Ba box 2D được tính bằng ảnh tích phân, dùng cùng ba bề rộng ở hai trục. Phương sai mỗi box là (w²−1)/12; chọn hai bề rộng lẻ kề nhau để tổng gần sigma². sigma_eff có thể khác sigma vì lượng tử hóa bề rộng, đặc biệt khi sigma nhỏ. Gaussian tham chiếu là kernel giải tích lấy mẫu, cắt tại ceil(4 sigma), chuẩn hóa; không coi ba box là Gaussian chính xác.

Seed 20261018, 3 ảnh 192×256: bậc thang đứng, bậc thang nghiêng 25°, dải sáng rộng 12 px; lấy mẫu 4×4 và thêm nhiễu Gaussian std=6. GT là đường biên liên tục của hình lý tưởng. Loại viền 40 px khỏi phép đo để padding không tạo lợi thế. Cả hai nhánh dùng cùng Sobel tự tính, float64, NMS 4 hướng/hysteresis NumPy, ngưỡng 20/50 và L2; chỉ bước làm mượt khác nhau. Logic NMS/hysteresis dùng lại từ canny_edges của nhóm ở Bài 3, có nguồn AI, sao chép cục bộ để Bài 2 chạy độc lập; không gọi Canny thư viện.

Phép đo kernel là L1/RMSE/relativeL2 của kernel1D đã căn tâm; kernel2D là tích ngoài. Image RMSE/maxabs đo giá trị xám trong nội thất. Khoảng cách GT→detection và detection→GT được báo riêng với recall/precision trong 1 px; không coi việc bỏ mất biên là sai số 0. CSV comparison ghi chênh lệch định vị và recall (box−Gaussian) cho từng sigma/ảnh.

Các sigma đã thử đạt đồng thời mọi ảnh theo tiêu chí thực dụng: **[1.0, 1.4, 2.0, 3.0, 4.0]**. Tiêu chí đặt trước: |chênh mean GT→detection|≤0.25px, |chênh recall|≤0.02, và cả precision/recall của hai nhánh ≥0.95. Đây là ngưỡng thực dụng cho bộ ảnh này, không phải kiểm định ý nghĩa thống kê hoặc một mốc sigma phổ quát. Khi sigma lớn so với dải 12 px, biên gần nhau bị dịch hoặc mất; cần đọc recall cùng sai số. Không kết luận “từ một sigma nào trở lên luôn không có khác biệt”.

Bảng tóm tắt đo được (mean trên 3 ảnh, không dùng thay bảng từng ảnh):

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


![Kernel Gaussian và ba box](../results/adaptive_threshold/box_gaussian_kernels.png)

![Định vị biên và recall theo sigma](../results/adaptive_threshold/box_gaussian_canny_curves.png)

![Cùng pipeline Canny, chỉ thay smoothing; đỏ là GT](../results/adaptive_threshold/box_gaussian_canny_examples.png)

CSV chi tiết: [kernel](../results/adaptive_threshold/box_gaussian_kernel_metrics.csv), [ảnh](../results/adaptive_threshold/box_gaussian_image_metrics.csv), [Canny từng nhánh](../results/adaptive_threshold/box_gaussian_canny_metrics.csv), [chênh lệch](../results/adaptive_threshold/box_gaussian_canny_comparison.csv). Cấu hình/GT/seed: [metadata](../results/adaptive_threshold/box_gaussian_environment.json).


**Nguồn mã hiện tại:** Tự triển khai thuật toán bằng NumPy, có AI hỗ trợ viết/sửa mã; người dùng xác nhận **chưa chỉnh sửa**. Đây không phải lời xác nhận mã do sinh viên tự viết. Giữ nguyên lịch sử khai báo AI; điều kiện nguồn mã của PDF5.1 cần được giảng viên chấp nhận riêng.
