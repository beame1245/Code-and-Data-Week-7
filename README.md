# UET.AI2010 – Buổi 8: Mã nguồn và dữ liệu

Bộ bài thực hành gồm 14 chương trình gốc trong thư mục `code/`, một chương trình bổ sung để so sánh k-NN và MLP trên Iris, và các bộ dữ liệu trong `data/`.

## 1. Yêu cầu môi trường

- Python 3
- NumPy
- pandas
- scikit-learn
- matplotlib

Cài thư viện:

```bash
python -m pip install -r requirements.txt
```

## 2. Sinh lại dữ liệu và chạy tất cả bài

Chạy từ thư mục gốc của dự án:

```bash
python run_all.py
```

Lệnh trên gọi `gen_data.py` để tạo lại ba tệp CSV với seed cố định, sau đó chạy lần lượt các chương trình `code/01_*.py` đến `code/15_*.py`. Kết quả đầy đủ được lưu ở `results/run_all.txt`.

Có thể chạy riêng từng bài, ví dụ:

```bash
python code/01_linreg.py
python code/04_knn_scratch.py
python code/15_iris_knn_mlp.py
```

Không chạy các tệp từ bên trong thư mục `code/`, vì đường dẫn dữ liệu được viết tương đối từ thư mục gốc.

## 3. Dữ liệu

| Tệp | Nội dung | Số dòng dữ liệu |
|---|---|---:|
| `data/diem_thi.csv` | Số giờ học, số buổi vắng, điểm và nhãn đậu | 60 |
| `data/khach_hang.csv` | Thu nhập và điểm chi tiêu | 150 |
| `data/iris.csv` | Bốn đặc trưng hoa Iris và nhãn lớp | 150 |

`gen_data.py` dùng seed cố định để có thể tái tạo dữ liệu. Tệp Iris được lấy từ bộ dữ liệu Iris có sẵn trong scikit-learn.

## 4. Danh sách chương trình

| Tệp | Nội dung thực hành |
|---|---|
| `01_linreg.py` | Hồi quy tuyến tính dự đoán điểm |
| `02_gradient_descent.py` | Tối ưu bằng Gradient Descent |
| `03_logistic.py` | Hồi quy Logistic dự đoán đậu/trượt |
| `04_knn_scratch.py` | Cài đặt k-NN cơ bản bằng NumPy trên Iris |
| `05_tree.py` | Decision Tree và luật NẾU–THÌ |
| `06_kmeans_scratch.py` | Cài đặt K-means cơ bản |
| `07_qlearning.py` | Q-learning trong môi trường lưới 4×4 |
| `08_perceptron.py` | Perceptron với AND, OR, XOR |
| `09_forward_backward.py` | Lan truyền tới và lan truyền ngược |
| `10_mlp_scratch.py` | MLP tự cài đặt giải bài toán XOR |
| `11_moons.py` | So sánh Logistic, k-NN, cây quyết định và MLP |
| `12_digits.py` | MLP phân loại chữ số viết tay |
| `13_conv.py` | Tích chập Sobel trên ảnh chữ số 8×8 |
| `14_regularization.py` | So sánh các cách điều chuẩn MLP |
| `15_iris_knn_mlp.py` | So sánh k-NN và MLP trên cùng tập kiểm tra Iris bằng scikit-learn |

## 5. Kết quả và báo cáo

- Báo cáo thảo luận, phương pháp, bảng kết quả và phần chuẩn bị buổi sau: [`REPORT.md`](REPORT.md).
- Log đầu ra được lưu tại `results/run_all.txt`.

## 6. Đưa dự án lên GitHub

Repository: https://github.com/beame1245/Code-and-Data-Week-7

Sau khi tải dự án về máy, có thể cập nhật các thay đổi bằng Git:

```bash
git add .
git commit -m "Update UET AI week 8 exercises"
git push
```

Không đưa mật khẩu, personal access token hoặc tệp bí mật vào repository.
