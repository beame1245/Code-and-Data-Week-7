# UET.AI2010 – Bài thực hành mã nguồn và dữ liệu

Repository chứa 14 chương trình Python gốc theo thứ tự slide, một chương trình bổ sung so sánh k-NN và MLP trên bộ dữ liệu Iris, dữ liệu CSV, báo cáo và log chạy.

## Cấu trúc

- `code/01_*.py` đến `code/14_*.py`: 14 chương trình thực hành gốc.
- `code/15_iris_knn_mlp.py`: so sánh k-NN và MLP trên cùng tập kiểm tra Iris bằng scikit-learn.
- `data/diem_thi.csv`, `data/khach_hang.csv`, `data/iris.csv`: dữ liệu đi kèm.
- `gen_data.py`: sinh lại dữ liệu tổng hợp với seed cố định và tái tạo CSV Iris.
- `run_all.py`: chạy trình sinh dữ liệu và lần lượt 15 chương trình.
- `results/run_all.txt`: log của lần chạy kiểm thử đã ghi nhận.
- `notebooks/Bai_7_Run_Results.ipynb`: notebook Colab/Jupyter có các câu lệnh và log kết quả chạy đã ghi nhận.
- `REPORT.md`: báo cáo kết quả, so sánh mô hình và trả lời câu hỏi thảo luận.

## Yêu cầu

Python 3, NumPy, pandas, scikit-learn và matplotlib.

Cài thư viện:

```bash
python -m pip install -r requirements.txt
```

## Mở notebook có câu lệnh và kết quả

Mở [`notebooks/Bai_7_Run_Results.ipynb`](notebooks/Bai_7_Run_Results.ipynb) trực tiếp trong GitHub hoặc mở bằng Google Colab. Notebook có lệnh clone repository, cài thư viện và chạy toàn bộ chương trình; cell chạy có lưu log kết quả của lần kiểm thử đã ghi nhận. Có thể chạy lại cell cuối để tạo kết quả mới.

## Chạy toàn bộ bài

Chạy từ thư mục gốc của repository:

```bash
python gen_data.py
python run_all.py
```

`run_all.py` tự gọi `gen_data.py` trước khi chạy các chương trình trong `code/`, vì vậy chỉ cần chạy `python run_all.py` cũng đủ để tái tạo dữ liệu và thực thi toàn bộ 15 chương trình. Kết quả được lưu tại `results/run_all.txt`.

Có thể chạy riêng bài so sánh Iris:

```bash
python code/15_iris_knn_mlp.py
```

## Kết quả Iris

Trong lần chạy được ghi trong báo cáo, k-NN đạt 41/45 (91.1%) và MLP đạt 42/45 (93.3%). Hai mô hình sử dụng cùng phép chia train/test phân tầng và chuẩn hóa đặc trưng trong pipeline. Xem chi tiết thiết lập, confusion matrix và thảo luận trong [REPORT.md](REPORT.md).

## Lưu ý

- Hãy chạy lệnh từ thư mục gốc để các đường dẫn tương đối đến `data/` hoạt động chính xác.
- Kết quả có thể chênh lệch nhẹ giữa các phiên bản thư viện.
- Không đưa mật khẩu, personal access token hoặc thông tin bí mật vào repository.
