# CreditFraud-Detection

Dự án xây dựng hệ thống phát hiện giao dịch thẻ tín dụng gian lận (**Credit Card Fraud Detection**), hướng tới triển khai quy trình **MLOps** hoàn chỉnh từ tiền xử lý dữ liệu, huấn luyện mô hình đến đóng gói và vận hành.

## Giới thiệu

- **Bài toán:** Phân loại nhị phân giao dịch thẻ tín dụng (`0`: Hợp lệ, `1`: Gian lận).
- **Dữ liệu:** [Credit Card Fraud Detection Dataset 2023](https://www.kaggle.com/datasets/nelgiriyewithana/credit-card-fraud-detection-dataset-2023) gồm **568.630** giao dịch với 28 đặc trưng ẩn danh (`V1`–`V28`) và giá trị giao dịch (`Amount`). Sau bước làm sạch và khử trùng lặp chống rò rỉ dữ liệu, **552.035** mẫu được chia phân tầng theo tỷ lệ **70% Train / 15% Valid / 15% Test**.
- **Mô hình:** So sánh giữa **Logistic Regression** (baseline) và **LightGBM**.

```text
CreditFraud-Detection/
├── data/               # Dữ liệu gốc & dữ liệu đã qua xử lý (không đẩy lên Git)
├── models/             # Mô hình (.pkl) và báo cáo đánh giá metrics.json
├── src/                # Mã nguồn xử lý dữ liệu (preprocess.py) & huấn luyện (train.py)
├── tests/              # Unit tests
├── Dockerfile          # Đóng gói môi trường phục vụ MLOps
└── requirements.txt
```

## Kết quả thực nghiệm (Tập Test)

| Mô hình | ROC-AUC | PR-AUC | Precision | Recall | F1-Score |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Logistic Regression** *(Baseline)* | 0.9938 | 0.9949 | 0.9783 | 0.9515 | 0.9647 |
| **LightGBM** | **1.0000** | **0.9999** | **0.9996** | **1.0000** | **0.9998** |

*(Chi tiết kết quả trên cả hai tập `valid` và `test` được lưu tại `models/metrics.json` sau khi huấn luyện.)*

## Cách chạy dự án

### 1. Chuẩn bị dữ liệu
Tải tệp `creditcard_2023.csv` từ Kaggle và đặt vào `data/creditcard_2023.csv`, hoặc dùng Kaggle CLI:

```bash
kaggle datasets download -d nelgiriyewithana/credit-card-fraud-detection-dataset-2023 -p data --unzip
```

### 2. Chạy trên môi trường Local

```bash
pip install -r requirements.txt

# Tiền xử lý & chia tập dữ liệu
python -m src.preprocess

# Huấn luyện & đánh giá mô hình
python -m src.train

# Chạy kiểm thử
python -m pytest -v
```

### 3. Chạy bằng Docker

```bash
docker build -t credit-fraud:latest .

docker run --rm -v "${PWD}/data:/app/data" credit-fraud:latest python -m src.preprocess
docker run --rm -v "${PWD}/data:/app/data" -v "${PWD}/models:/app/models" credit-fraud:latest python -m src.train
```

## MLOps *(Đang phát triển)*

Phần tích hợp pipeline MLOps (tracking, model registry, serving API, CI/CD & monitoring) sẽ được cập nhật ở giai đoạn tiếp theo.
