# CreditFraud-Detection

Dự án xây dựng hệ thống phát hiện giao dịch thẻ tín dụng gian lận (**Credit Card Fraud Detection**), hướng tới triển khai quy trình **MLOps** hoàn chỉnh từ tiền xử lý dữ liệu, huấn luyện mô hình đến đóng gói và vận hành.

## Giới thiệu

- **Bài toán:** Phân loại nhị phân giao dịch thẻ tín dụng (`0`: Hợp lệ, `1`: Gian lận).
- **Dữ liệu:** [Credit Card Fraud Detection Dataset 2023](https://www.kaggle.com/datasets/nelgiriyewithana/credit-card-fraud-detection-dataset-2023) gồm **568.630** giao dịch với 28 đặc trưng ẩn danh (`V1`–`V28`) và giá trị giao dịch (`Amount`). Sau bước làm sạch và khử trùng lặp chống rò rỉ dữ liệu, **552.035** mẫu được chia phân tầng theo tỷ lệ **70% Train / 15% Valid / 15% Test**.
- **Mô hình:** So sánh giữa **Logistic Regression** (baseline) và **LightGBM**.

```text
CreditFraud-Detection/
├── data/               # Dữ liệu gốc & dữ liệu đã qua xử lý (không đẩy lên Git)
├── models/             # Mô hình (.pkl, fraud_pipeline.onnx) và báo cáo metrics.json
├── src/                # Mã nguồn preprocess.py, train.py, tracking.py, serve.py
├── tests/              # Unit tests
├── Dockerfile          # Multi-stage: target serve (ONNX, mặc định) và train
└── pyproject.toml      # Quản lý phụ thuộc tách nhóm (serve mặc định, [train], [dev])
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
pip install -e ".[train,dev]"

# Tiền xử lý & chia tập dữ liệu
python -m src.preprocess

# Huấn luyện, đánh giá & export ONNX
python -m src.train

# Chạy kiểm thử
python -m pytest -v
```

### 3. Chạy bằng Docker

Dockerfile dùng multi-stage build với hai image đích (đọc phụ thuộc trực tiếp từ `pyproject.toml`), giúp image phục vụ cực nhẹ nhờ chạy bằng ONNX Runtime thay vì mang theo `scikit-learn`, `scipy`, `pandas`, `lightgbm`, `mlflow`:

| Target | Nhóm phụ thuộc (`pyproject.toml`) | Nội dung | Dùng cho |
| :--- | :--- | :--- | :--- |
| `serve` *(mặc định)* | `dependencies` (`fastapi`, `uvicorn`, `numpy`, `onnxruntime`) | Chỉ `src/serve.py`, user không phải root, có `HEALTHCHECK` | Chạy API |
| `train` | `.[train]` | Toàn bộ `src/`, LightGBM, MLflow, export ONNX | Tiền xử lý và huấn luyện |

```bash
docker build -t credit-fraud:serve .
docker build -t credit-fraud:train --target train .

# Tiền xử lý và huấn luyện (MLflow trong container lưu ở ./mlflow-docker)
docker run --rm -v "${PWD}/data:/app/data" credit-fraud:train python -m src.preprocess
docker run --rm -v "${PWD}/data:/app/data" -v "${PWD}/models:/app/models" \
    -v "${PWD}/mlflow-docker:/app/mlflow" credit-fraud:train

# Chạy Serving API, mô hình mount chỉ-đọc từ models/
docker run --rm -p 8000:8000 -v "${PWD}/models:/app/models:ro" credit-fraud:serve
```

Container train không dùng chung `mlflow.db` của máy host, vì đường dẫn artifact trong đó là đường dẫn của host. Khi có MLflow tracking server, truyền `-e MLFLOW_TRACKING_URI=http://<host>:5000` để mọi nơi log về cùng một chỗ.

## Experiment Tracking (MLflow, local)

Mỗi lần chạy `python -m src.train` sẽ tự log lên MLflow, lưu tại `mlflow.db` (SQLite) và `mlruns/` (artifact). Cả hai đều không đẩy lên Git.

| Run | Nội dung được log |
| :--- | :--- |
| `training` (run cha) | Thư mục dữ liệu, thời điểm tiền xử lý, số đặc trưng, loại scaler, ngưỡng, số dòng mỗi tập; file `metrics.json` và `metadata.json` |
| `logistic_regression` (run con) | Siêu tham số; ROC-AUC, PR-AUC, Precision, Recall, F1 và 4 ô ma trận nhầm lẫn trên valid/test; mô hình |
| `lightgbm` (run con) | Như trên, thêm `best_iteration` và learning curve loss/PR-AUC theo từng vòng boosting (`curve_*`) |

Pipeline LightGBM (scaler + mô hình) được đăng ký vào Model Registry với tên **`credit-fraud-lightgbm`**, nhận đặc trưng thô.

```bash
python -m src.train                                   # log vào sqlite:///mlflow.db
python -m src.train --experiment-name thu-nghiem-moi  # experiment khác
python -m src.train --no-mlflow                       # không log
mlflow ui --backend-store-uri sqlite:///mlflow.db     # mở http://127.0.0.1:5000
```

Đổi nơi lưu bằng `--tracking-uri` hoặc biến môi trường `MLFLOW_TRACKING_URI`.

## Serving API (FastAPI + ONNX Runtime)

API nạp `models/fraud_pipeline.onnx` (scaler + LightGBM) và ngưỡng trong `models/metrics.json`. Đầu vào là giao dịch **chưa chuẩn hóa**: `V1`–`V28` và `Amount`; pipeline ONNX tự chuẩn hóa giống lúc train.

```bash
uvicorn src.serve:app --host 0.0.0.0 --port 8000   # tài liệu: http://localhost:8000/docs
```

| Method | Endpoint | Mô tả |
| :--- | :--- | :--- |
| GET | `/health` | Trạng thái API và mô hình đã được nạp hay chưa |
| GET | `/model-info` | Tên mô hình, thời điểm train, ngưỡng, danh sách đặc trưng, chỉ số trên tập test |
| POST | `/predict` | Dự đoán một giao dịch |
| POST | `/predict/batch` | Dự đoán tối đa 1000 giao dịch mỗi lần |

Ví dụ phản hồi của `/predict`:

```json
{ "fraud_probability": 0.0013, "is_fraud": false, "threshold": 0.5 }
```

Đầu vào sai kiểu, thiếu trường, thừa trường, `NaN`/`inf` hoặc `Amount` âm bị từ chối với mã `422`. Nếu chưa có mô hình, API vẫn chạy và trả `503` cho các endpoint dự đoán. Đổi thư mục mô hình bằng biến môi trường `MODEL_DIR`.


