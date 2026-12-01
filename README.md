
# XÂY DỰNG VÀ ĐÁNH GIÁ MÔ HÌNH MACHINE LEARNING TRONG DỰ BÁO RỦI RO TÍN DỤNG

## 1. Giới thiệu đề tài

Đề tài xây dựng và đánh giá các mô hình Machine Learning nhằm dự báo khả năng khách hàng gặp khó khăn trong quá trình thanh toán khoản vay dựa trên bộ dữ liệu Home Credit Default Risk.

Hệ thống được xây dựng dưới dạng ứng dụng web, hỗ trợ dự báo rủi ro tín dụng, tính điểm tín dụng và quản lý lịch sử dự báo.

## 2. Công nghệ sử dụng

- Python 3.12
- Pandas, NumPy
- Scikit-learn
- XGBoost
- Imbalanced-learn
- Matplotlib, Plotly
- Streamlit
- PostgreSQL
- SQLAlchemy
- Visual Studio Code

## 3. Các mô hình thực nghiệm

- Logistic Regression
- Decision Tree
- Random Forest
- XGBoost

Mô hình được lựa chọn: XGBoost không sử dụng SMOTENC, với ngưỡng phân loại 0.15.

## 4. Kết quả đánh giá mô hình

Kết quả trên tập Test:

| Chỉ số | Kết quả |
|---|---:|
| Accuracy | 0.8507 |
| Precision | 0.2609 |
| Recall | 0.4634 |
| F1-score | 0.3338 |
| ROC-AUC | 0.7812 |
| PR-AUC | 0.2776 |
| Brier Score | 0.0661 |

## 5. Chức năng hệ thống

- Dự báo rủi ro tín dụng khách hàng.
- Tính điểm và phân nhóm điểm tín dụng.
- Mô phỏng kịch bản thay đổi thông tin khoản vay.
- Dự báo hàng loạt bằng file CSV.
- Lưu trữ và tra cứu lịch sử dự báo.

## 6. Cấu trúc thư mục

    Credit-risk/
    ├── database/
    ├── dataset/
    │   ├── home-credit-default-risk/
    │   └── processed/
    ├── models/
    ├── notebooks/
    ├── web_app/
    │   └── app.py
    ├── .gitignore
    ├── requirements.txt
    └── README.md

## 7. Hướng dẫn cài đặt

### 7.1. Tạo môi trường ảo

    python -m venv .venv

### 7.2. Kích hoạt môi trường ảo trên Windows

    .venv\Scripts\activate

### 7.3. Cài đặt thư viện

    pip install -r requirements.txt

### 7.4. Cấu hình cơ sở dữ liệu

Tạo cơ sở dữ liệu PostgreSQL có tên credit_risk_db.

Tạo file .env tại thư mục gốc của dự án:

    DB_HOST=localhost
    DB_PORT=5432
    DB_NAME=credit_risk_db
    DB_USER=postgres
    DB_PASSWORD=your_password

Thay your_password bằng mật khẩu PostgreSQL trên máy.

Khởi tạo các bảng cơ sở dữ liệu theo thiết kế của hệ thống.

### 7.5. Khởi chạy ứng dụng

    streamlit run web_app/app.py

Truy cập ứng dụng tại:

http://localhost:8501

## 8. Nguồn dữ liệu

Home Credit Default Risk - Kaggle

https://www.kaggle.com/competitions/home-credit-default-risk/data

Người sử dụng cần tuân thủ các điều khoản sử dụng dữ liệu của cuộc thi.

## 9. Link phần mềm demo

(https://credit-risk-datn.streamlit.app/)

## 10. Phạm vi sử dụng

Hệ thống được xây dựng phục vụ mục đích nghiên cứu và đồ án tốt nghiệp.

Kết quả dự báo và điểm tín dụng mang tính tham khảo, không phải điểm tín dụng chính thức và không thay thế quy trình thẩm định tín dụng tại các tổ chức tài chính.
