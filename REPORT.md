# Báo cáo thực hành – UET.AI2010

**Chủ đề:** Mã nguồn và dữ liệu – buổi 8  
**Ngày thực hiện:** 17/12/2026  
**Hạn nộp theo slide:** hết ngày 17/12/2026

## 1. Mục tiêu

1. Sinh và đọc các bộ dữ liệu CSV đi kèm.
2. Chạy 14 chương trình Python gốc theo thứ tự slide.
3. Demo phân loại hoa Iris bằng k-NN và MLP của scikit-learn, so sánh trên cùng tập kiểm tra.
4. Trả lời câu hỏi thảo luận về hệ chuyên gia, học máy và học sâu.

## 2. Môi trường

- Python 3.13.5
- NumPy 2.3.5
- pandas 2.2.3
- scikit-learn 1.8.0
- matplotlib 3.10.8

## 3. Dữ liệu

Dự án có ba bộ dữ liệu:
- `data/diem_thi.csv`: 60 mẫu; giờ học, số buổi vắng, điểm và nhãn đậu.
- `data/khach_hang.csv`: 150 mẫu; thu nhập và điểm chi tiêu.
- `data/iris.csv`: 150 mẫu; bốn đặc trưng hoa, nhãn số và tên loài.

`gen_data.py` dùng seed cố định để tái tạo dữ liệu tổng hợp. Bộ Iris được lấy từ dữ liệu Iris tích hợp trong scikit-learn.

## 4. Kết quả 14 chương trình gốc

| STT | Chương trình | Kết quả lần chạy |
|---:|---|---|
| 1 | Linear Regression | RMSE 0.71; R² 0.897; dự đoán 6.60 điểm cho ví dụ 6 giờ học và vắng 1 buổi. |
| 2 | Gradient Descent | MSE giảm từ 30.053 xuống 0.652; tham số cuối w=0.873, b=0.915. |
| 3 | Logistic Regression | Accuracy 0.867. |
| 4 | k-NN tự cài đặt | Iris, k=5: accuracy 0.978 (44/45). |
| 5 | Decision Tree | Accuracy 0.933. |
| 6 | K-means tự cài đặt | Hội tụ sau 8 vòng lặp; kích thước cụm [50, 60, 40]. |
| 7 | Q-learning | Sau 2000 episode, chương trình in chính sách di chuyển trên lưới 4×4 tới đích G và tránh ô bẫy X. |
| 8 | Perceptron | AND 1.00; OR 1.00; XOR 0.50. |
| 9 | Forward/Backward | Đầu ra ẩn [0.646, 0.668]; dự đoán 0.542; loss 0.210. |
| 10 | MLP tự cài đặt | Loss giảm từ 0.2749 xuống 0.0006; đầu ra XOR xấp xỉ [0.02, 0.98, 0.98, 0.03]. |
| 11 | So sánh trên Moons | Test accuracy: Logistic 0.908; k-NN 0.950; cây 0.908; MLP 0.942. |
| 12 | MLP trên Digits | 1797 mẫu, 64 đặc trưng; train accuracy 1.000, test accuracy 0.976. |
| 13 | Tích chập | Ảnh 8×8 được biến thành bản đồ đặc trưng 6×6 bằng bộ lọc Sobel 3×3. |
| 14 | Regularization | Không điều chuẩn train/test 0.906/0.850; weight decay 0.883/0.858; early stopping 0.778/0.800. |

**Tình trạng chạy:** 14/14 chương trình gốc kết thúc với exit code 0 trong môi trường nêu trên.

## 5. Hoạt động Iris: k-NN và MLP bằng scikit-learn

Chương trình bổ sung: `code/15_iris_knn_mlp.py`.

Thiết lập:
- 150 mẫu, 4 đặc trưng.
- Chia train/test 70/30; `random_state=42`, `stratify=y`.
- Cùng một tập test gồm 45 mẫu cho cả hai mô hình.
- Cả hai mô hình đặt `StandardScaler` trong pipeline; scaler chỉ fit trên tập train để tránh rò rỉ dữ liệu kiểm tra.
- k-NN: `KNeighborsClassifier(n_neighbors=5)`.
- MLP: `MLPClassifier(hidden_layer_sizes=(8,), max_iter=3000, random_state=0)`.

| Mô hình | Dự đoán đúng | Test accuracy |
|---|---:|---:|
| k-NN (k=5) | 41/45 | 91.1% |
| MLP (8 neuron ẩn) | 42/45 | 93.3% |

Ma trận nhầm lẫn, hàng là nhãn thật và cột là nhãn dự đoán (thứ tự lớp 0, 1, 2):

**k-NN**
```
[[15,  0,  0],
 [ 0, 15,  0],
 [ 0,  4, 11]]
```

**MLP**
```
[[15,  0,  0],
 [ 0, 14,  1],
 [ 0,  2, 13]]
```

Trong lần chạy này, MLP cao hơn k-NN 2.2 điểm phần trăm, tương đương một mẫu kiểm tra. Chênh lệch nhỏ và chỉ phản ánh một lần chia train/test, không chứng minh MLP luôn tốt hơn.

Lưu ý: k-NN tự cài đặt ở bài 04 đạt 44/45 = 97.8%, nhưng dùng cách tiền xử lý khác. Không nên so sánh trực tiếp con số đó với kết quả 91.1% và 93.3% của thí nghiệm chuẩn hóa ở trên.

### Nhận xét sự khác biệt

- **k-NN** dự đoán bằng cách tìm các mẫu huấn luyện gần nhất rồi bỏ phiếu. Phương pháp dễ hiểu, ít huấn luyện, nhưng dự đoán có thể chậm khi dữ liệu lớn và nhạy với khoảng cách/chuẩn hóa.
- **MLP** học trọng số bằng lan truyền tới và lan truyền ngược. MLP có thể học ranh giới phi tuyến, nhưng cần chọn kiến trúc, siêu tham số và tốn công huấn luyện hơn.
- Với phép chia dữ liệu này, cả hai đều trên 90%. Cần nhiều lần chia hoặc cross-validation để đánh giá độ ổn định.

## 6. Câu hỏi thảo luận

### Khi nào nên dùng hệ chuyên gia thay vì học máy?

Hệ chuyên gia phù hợp khi tri thức có thể viết thành các quy tắc rõ ràng do chuyên gia xác định, và kết quả cần nhất quán, dễ kiểm tra, dễ giải thích. Ví dụ: kiểm tra quy trình theo điều kiện cố định, áp dụng quy định nghiệp vụ hoặc tư vấn trong phạm vi hẹp bằng luật IF–THEN.

Học máy phù hợp khi khó viết thủ công toàn bộ quy tắc nhưng có dữ liệu đại diện để mô hình học mẫu. Trong thực tế có thể kết hợp: hệ chuyên gia giữ các luật bắt buộc, mô hình học máy xử lý nhận dạng hoặc dự đoán.

### Vì sao học sâu thường cần nhiều dữ liệu và năng lực tính toán lớn?

Mạng sâu có nhiều lớp và tham số cần học. Dữ liệu đa dạng giúp mô hình học được quan hệ có thể khái quát sang dữ liệu mới; nếu dữ liệu ít hoặc không đại diện, mô hình dễ học lệch hoặc quá khớp.

Huấn luyện gồm nhiều phép nhân ma trận/tensor trong lan truyền tới và tính gradient trong lan truyền ngược, lặp lại qua nhiều batch và epoch. Vì thế mô hình lớn thường cần thời gian, RAM/VRAM và tính toán song song. GPU hoặc TPU có thể tăng tốc các phép toán tensor. Tuy nhiên, học chuyển giao, mô hình tiền huấn luyện và tăng cường dữ liệu có thể giảm yêu cầu dữ liệu/tính toán.

## 7. Phân biệt các phương pháp đã thực hành

| Phương pháp | Mục tiêu | Đặc điểm |
|---|---|---|
| Linear Regression | Dự đoán giá trị liên tục | Mô hình hóa quan hệ tuyến tính; thường đánh giá bằng RMSE, R². |
| Logistic Regression | Phân lớp | Ước lượng xác suất thuộc lớp. |
| k-NN | Phân lớp dựa trên láng giềng | Dựa vào khoảng cách với các mẫu train. |
| Decision Tree | Phân lớp theo luật | Chia dữ liệu bằng các điều kiện; có thể diễn giải. |
| K-means | Phân cụm | Không cần nhãn; gom điểm quanh k tâm cụm. |
| Q-learning | Học tăng cường | Học giá trị hành động từ phần thưởng khi tương tác môi trường. |
| Perceptron | Phân lớp tuyến tính | Một ranh giới tuyến tính; cấu hình đơn không giải được XOR. |
| MLP | Học biểu diễn/phân lớp phi tuyến | Nhiều lớp, dùng lan truyền ngược để học trọng số. |
| Convolution | Trích xuất đặc trưng không gian | Bộ lọc trượt trên ảnh để nhận biết cấu trúc cục bộ. |
| Regularization | Hạn chế quá khớp | Điều chỉnh trọng số hoặc dừng sớm để cải thiện khả năng khái quát. |

## 8. Chuẩn bị buổi sau: CPU, GPU, TPU

Slide giao nhiệm vụ tìm hiểu CPU, GPU và TPU nhưng không cung cấp nội dung cụ thể các slide AIT1001 Bài 01 (14–15) và Bài 03 (12–15). Bảng dưới là ghi chú khái quát theo chủ đề, không phải nội dung trích nguyên văn từ những slide chưa được cung cấp.

| Phần cứng | Đặc điểm | Vai trò thường gặp trong AI |
|---|---|---|
| CPU | Bộ xử lý đa dụng, linh hoạt, mạnh về điều phối tác vụ đa dạng. | Tiền xử lý dữ liệu, điều phối chương trình, xử lý tác vụ nhỏ/tuần tự. |
| GPU | Nhiều đơn vị xử lý, thông lượng cao cho tính toán song song. | Tăng tốc phép nhân ma trận/tensor trong huấn luyện và suy luận. |
| TPU | Bộ tăng tốc chuyên biệt cho phép toán tensor/học máy. | Tăng tốc phép toán ma trận và tensor trong mô hình/framework được hỗ trợ. |

Ghi nhớ: CPU đa dụng và điều phối; GPU mạnh về song song; TPU chuyên biệt cho tensor/AI. Không có loại nào luôn tốt nhất; lựa chọn phụ thuộc mô hình, phần mềm, dữ liệu, chi phí và yêu cầu triển khai.

## 9. Chạy lại và kiểm chứng

Tại thư mục gốc dự án:

```bash
python -m pip install -r requirements.txt
python run_all.py
```

`run_all.py` sinh dữ liệu, chạy 15 chương trình trong `code/` và lưu log tại `results/run_all.txt`.

## 10. Kết luận

Đã chạy 14 chương trình gốc, bổ sung thí nghiệm so sánh k-NN và MLP trên Iris bằng scikit-learn, đồng thời tổng hợp phần thảo luận và ghi chú phần cứng AI. Kết quả cho thấy độ chính xác phụ thuộc thuật toán, tiền xử lý, cách chia dữ liệu và siêu tham số; cần so sánh trong điều kiện được kiểm soát.
