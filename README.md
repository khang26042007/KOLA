# KOLA - Hệ thống giám sát quy trình rửa tay ngoại khoa trong phòng mổ

Tỉ lệ rửa tay đủ các bước, đủ thời gian tại các phòng mổ hiện nay chỉ đạt khoảng `60%`. Theo như chia sẻ từ Bệnh viện Bạch Mai - Hà Nội, hiện nay chưa có giải pháp nào để giám sát quy trình rửa tay của nhân viên y tế trước khi bước vào phòng mổ, cũng như chưa có bộ dữ liệu chính thức nào để train các model giám sát. Chính vì lí do ấy, dự án `KOLA` ra đời.

Dự án được xây dựng từ đầu, từ thiết kế cột treo camera, chọn góc cho camera đến bước thu data từ `5 bạn tình nguyện viên` với các bước rửa tay đã được Bộ y tế sử dụng `(tổng cộng 540 video)`, cho đến bước train model và đạt kết quả `90% F1-score ở cả tập val và tập test với tốc độ 20 ms/1 cửa sổ`. Bên cạnh đó, dự án cũng dành được `giải Nhất tại HealthTech Connect (2026) - do Viện Khoa học Công nghệ và Sức khỏe Đại học Bách khoa Hà Nội tổ chức`.

Dự án được bắt đầu từ tháng 8/2026 - tháng 11/2026 bởi 2 thành viên: Nguyễn Tiến Phú Khang (role research và engineer) cùng Hà Khánh Linh (role bussiness). Lưu ý: các role này chỉ là  để tham gia các cuộc thi, còn sản phẩm thực tế chưa được deploy thực tế.

# Dưới đây là quy trình dự án:

- Lưu ý: Dưới đây không phải toàn bộ kết quả mà code dự án chạy ra được, chỉ brief lại các thông số quan trọng trong dự án.

- Ảnh về các bước rửa tay:
![alt text](asserts/image-2.png)

# KOLA - Bước 0: Thu thập và kiểm soát chất lượng dữ liệu video rửa tay phòng mổ

**Quy trình:**
- Chia 18 lớp hành động (Classes): Tương ứng với 18 bước rửa tay ngoại khoa chi tiết (tách riêng tay trái/phải, cổ tay/cẳng tay/khuỷu tay...).
- Quay trên 1 camera `(1080p - 30fps)` được đặt cách mặt đất `211cm`, góc tạo bởi camera so với phương thẳng đứng (alpha): `tan(alpha) = 0.5`.

**Cụ thể 18 lớp hành động:**

- 1.1 và 1.2: ![alt text](asserts/image-3.png)

- 2.1->3 và 2.2.1->3: ![alt text](asserts/image-4.png)

- 3.1 và 3.2: ![alt text](asserts/image-5.png)

- 4.1 và 4.2: ![alt text](asserts/image-6.png)

- 5.1 và 5.2: ![alt text](asserts/image-7.png)

- 6.1 và 6.2: ![alt text](asserts/image-8.png)

- 7.1 và 7.2: ![alt text](asserts/image-9.png)

**Lưu ý:**
- Đây là link của bộ dữ liệu: <https://drive.google.com/drive/folders/1Ey_VfnnK1w7eipJlieabnl0pJdVKYi6R?usp=sharing>, để chạy lại, bạn hãy download bộ dữ liệu này về và để vào thư mục DATA.
- Nếu bạn có nhu cầu sử dụng bộ dữ liệu này, hãy nhắn tin qua gmail này để mình biết, mình rất welcome các bạn sử dụng dữ liệu với mục đích chính đáng (train model, mở competition, ...).

# KOLA - Bước 1: Lập Manifest, Kiểm Tra Log & Chia Tập Theo Người

**Đầu vào:** (KOLA/DATA) 
- Thư mục DATA chứa 540 video + file log (của 5 người: 3 nam + 2 nữ, 18 bước rửa tay).

**Quy trình:**
- Đối chiếu file log.csv trong DATA và số video thực có, cũng như số frames mỗi video (Đầy đủ số lượng video, một số video mất frames nhưng không đáng kể).
- Phân chia DATA theo người (`train`: P01, P04, P05 | `val`: P03 | `test`: P02), tránh rò rỉ dữ liệu và chia theo kích thước tay, cũng như cách rửa tay.

**Đầu ra:** (KOLA/CODE/work)
- `manifest.csv`: danh sách video hợp lệ.
- `classes.json`, `splits.json`: 18 nhãn và danh sách người từng tập.
- `qc_report.txt`: thống kê lại số lượng video, frames.

# KOLA - Bước 2: Trích Frame 1080p & Crop 2 Tay

**Lí do cần crop 2 tay:**
- Nếu ta đưa thằng cho các model deep learning frames đã cắt, hình cánh tay sẽ chỉ chiếm 10-20% khung hình, rất bé để mô hình nhận diện các bước là do môi trường hay do động tác thật sự. Kết quả cũng đã chứng minh, khi cho thẳng vào model, đánh giá trên tập val chỉ đạt 20%, trong khi tập test 100% (overfit cực kì nặng).

**Đầu vào:**
- `manifest.csv`, `classes.json` trong KOLA/CODE/work.
- Các video 1080p (30fps) trong KOLA/DATA.

**Quy trình:**
- Giảm tần suất lấy mẫu `(30fps -> 6fps)` do ở mỗi video, các frames không quá khác biệt.
- Sử dụng mô hình yolo11-pose giúp tìm keypoint trên cơ thể, chọn người lớn nhất xuyên suốt video (đạt chính xác 100%) và lấy bounding box từ `khuỷu tay đến đầu ngón tay`.
- Crop và resize bounding box về chuẩn `448x448`.

**Đầu ra:** (KOLA/CODE/work)
- Thư mục crops: chứa từng ảnh cho từng frames đã cắt.
- Thư mục grids: ảnh lưới tổng quan được ghép lại.

**Ví dụ về đầu ra crop ảnh:**
![alt text](asserts/image.png)
![alt text](asserts/image-1.png)

# KOLA - Bước 3: Huấn luyện và đánh giá mô hình nhận diện hành động/cử chỉ từ video ngắn (cửa sổ 1 giây) sử dụng kiến trúc TSM ResNet-50 được pretrain trên bộ dữ liệu Something-Something V2

**Đầu vào:** (KOLA/CODE/work) 
- `crops_adapt448.csv`: lấy thứ tự frames, nhãn, người thực hiện (trong tập nào lấy từ `splits.json`).
- Các tệp ảnh ứng với file csv, kích thước ảnh chuyển về `256x256`.
- Pretrain Checkpoint: tệp trọng số TSM ResNet50 trên tập Something-Something V2 (23.5M tham số).

**Quy trình:**
- Đưa bài toán về dạng `1s qua đã thực hiện hành động gì` vì có những động tác chỉ nhìn nguyên 1 frames riêng lẻ sẽ không thấy khác biệt, nên `sẽ lấy trung bình của 6 frames (1s) để cho ra kết quả`.
- Gộp `3.1, 3.2 -> 3` và `5.1, 5.2 -> 5` do các bước tay trái hay tay phải chủ động thực hiện gần như là tương tự và không ảnh hưởng.
- Nhân bản thêm dữ liệu bằng cách: lật ngang ảnh để `trái và phải đổi chỗ`, biến đổi ngẫu nhiên (`cắt, thu, phóng, xoay 12°, chỉnh màu, chuyển ảnh xám, xóa vùng ngẫu nhiên`).
- Sử dụng tối ưu hóa `AdamW`, và `Early Stopping` nếu model không cải thiện trong 6 epoch liên tiếp. 

**Đầu ra:** (KOLA/CODE/output)
- `best_model.pt`: trọng số cho model mạnh nhất.
- `confusion_matrix_val.png`, `confusion_matrix_test.png`: ma trận nhầm lẫn cho tập val và tập test.
- `train_report.txt`, `train_and_test_report.txt`: báo cáo về phần cứng, độ chính xác, tốc độ suy luận.

# Kết quả:
=== Danh gia cua so 1s tap val (P03) ===

  Loss         : 1.0587

  Window Acc   : 0.8831

  Window F1    : 0.8962

  Toc do       : 17.71 ms / cua so 1s (~56.5 win/s)

=== Danh gia cua so 1s tap test (P02) ===

  Loss         : 0.9866

  Window Acc   : 0.8968

  Window F1    : 0.9141
  
  Toc do       : 22.29 ms / cua so 1s (~44.9 win/s)

![alt text](asserts/image-10.png)