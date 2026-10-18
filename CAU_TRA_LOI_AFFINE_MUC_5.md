# Trả lời câu hỏi affine ở mục 5

Câu hỏi ở trang 13: có thể làm phép biến đổi affine “thích nghi theo vị trí” bằng tham số sinh từ lân cận không, và khi đó phép biến đổi có còn affine không?

**Có thể làm tham số phụ thuộc vị trí, nhưng ánh xạ thu được nhìn chung không còn là một phép affine toàn cục.** Với tọa độ $p=(x,y)^T$, phép affine có dạng

\[
f(p)=Ap+b,
\]

trong đó ma trận $A\in\mathbb{R}^{2\times2}$ và vectơ $b\in\mathbb{R}^2$ không đổi theo $p$. Cùng một bộ tham số áp dụng cho toàn ảnh. Phép affine bảo toàn tổ hợp affine; đặc biệt, nó đưa đường thẳng vào đường thẳng hoặc một điểm nếu ánh xạ suy biến.

Ta có thể xây dựng mô hình thích nghi

\[
f(p)=A(p)p+b(p),
\]

với $A(p),b(p)$ được ước lượng từ cửa sổ quanh $p$. Chẳng hạn, khi căn chỉnh hai ảnh, các đặc trưng khớp nhau trong từng vùng giúp ước lượng chuyển động cục bộ. Đây là cách đưa thông tin lân cận vào tham số của ánh xạ tọa độ. Tuy nhiên, dùng một công thức có hình thức giống affine tại mỗi điểm không bảo đảm toàn bộ ánh xạ là affine.

Ví dụ, lấy

\[
f(x,y)=(x,\;y+\alpha x^2),\qquad\alpha\ne0.
\]

Ta có thể viết $A(p)=I$, $b(p)=(0,\alpha x^2)^T$. Đường ngang $y=c$ được đưa thành đường $y'=c+\alpha(x')^2$, là parabol. Vì vậy ánh xạ này không affine toàn cục. Jacobian cũng cho thấy nguyên nhân:

\[
J_f(x,y)=
\begin{pmatrix}
1&0\\
2\alpha x&1
\end{pmatrix},
\]

thay đổi theo $x$. Trên miền mở liên thông, với $f$ khả vi liên tục, tiêu chuẩn chính xác là: $f$ affine khi và chỉ khi Jacobian không đổi trên toàn miền. Nếu $J_f=A_0$ không đổi, hàm $f(p)-A_0p$ có đạo hàm bằng không nên bằng một vectơ hằng $b_0$.

Không nên phát biểu tuyệt đối rằng “tham số thay đổi thì chắc chắn không affine”. Các phần phụ thuộc vị trí có thể triệt tiêu nhau. Ví dụ, với $A(p)$ bất kỳ và

\[
b(p)=b_0+[A_0-A(p)]p,
\]

ta vẫn có $f(p)=A_0p+b_0$. Do đó cần xét ánh xạ cuối cùng, không chỉ nhìn tên hay dạng tham số trung gian.

Một lựa chọn thực tế là **affine từng miền**: chia ảnh thành các tam giác rồi dùng một phép affine trong mỗi tam giác. Nếu các tam giác chung cạnh dùng cùng tọa độ đỉnh sau biến đổi, ánh xạ liên tục qua cạnh, tức có tính $C^0$. Nhưng Jacobian có thể đổi giữa hai tam giác, nên nói chung đây là biến dạng affine từng miền, chưa phải một phép affine duy nhất cho cả ảnh.

Cũng cần phân biệt hai ý. Nội suy song tuyến **giá trị pixel** chỉ là cách lấy mẫu mức xám tại tọa độ cần tra; nó không quyết định ánh xạ tọa độ có affine hay không. Tương tự, xấp xỉ một ánh xạ trơn bằng Jacobian quanh một điểm chỉ cho mô hình affine gần đúng tại đó, không chứng minh tính affine toàn cục.

Liên hệ với đề: CLAHE thay LUT theo vùng, ngưỡng thích nghi thay ngưỡng từ thống kê cửa sổ; cả hai minh họa việc tạo tham số từ lân cận. Hough đa tỉ lệ điều chỉnh độ phân giải trong các vùng quanh đỉnh của không gian tham số. Điểm chung hữu ích là cách thích nghi quyết định; còn “affine” là ràng buộc hình học riêng lên ánh xạ tọa độ.

**Trả lời miệng trong ba câu:**

> Có thể ước lượng ma trận và vectơ dịch chuyển từ lân cận từng vị trí để tạo một phép biến dạng thích nghi.
> Ánh xạ đó nhìn chung không affine toàn cục, vì Jacobian thay đổi và một đường thẳng có thể bị uốn cong.
> Nó chỉ còn affine toàn cục khi ánh xạ cuối cùng có Jacobian không đổi trên miền mở liên thông, kể cả trường hợp các tham số biến thiên triệt tiêu nhau.

*Phần trả lời do Codex (AI) soạn ngày 18/10/2026; người dùng xác nhận chưa chỉnh sửa mã trong phiên làm việc này.*
