# 📡 Mô hình Dự báo Khách hàng Rời bỏ Dịch vụ Viễn thông
**Customer Churn Prediction – Telco Dataset**

---

## 🗂️ Cấu trúc dự án

```
churn_prediction/
├── main.py            # Pipeline ML chính (EDA → Preprocessing → Training → Evaluation)
├── app.py             # Giao diện web Streamlit
├── requirements.txt   # Thư viện cần cài
├── .gitignore
├── README.md
├── data/              # Tự động tạo khi chạy lần đầu
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv
├── models/            # Tự động tạo sau khi train
│   ├── logistic_regression.pkl
│   ├── random_forest.pkl
│   ├── scaler.pkl
│   └── feature_names.pkl
└── plots/             # Biểu đồ xuất ra sau khi chạy main.py
    ├── confusion_matrix.png
    └── feature_importance.png
```

---

## ⚡ Cài đặt & Chạy

### 1. Clone repo
```bash
git clone https://github.com/<your-username>/churn_prediction.git
cd churn_prediction
```

### 2. Cài thư viện
```bash
pip install -r requirements.txt
```

### 3. Chạy pipeline ML (training + đánh giá)
```bash
python main.py
```
> Tự động tải dataset từ URL nếu chưa có, train 2 mô hình, in kết quả, lưu biểu đồ vào `plots/`.

### 4. Chạy giao diện web
```bash
streamlit run app.py
```
> Mở trình duyệt tại `http://localhost:8501`

---

## 📦 Dataset

- **Nguồn:** [Kaggle – Telco Customer Churn](https://www.kaggle.com/blastchar/telco-customer-churn)
- **Kích thước:** 7,043 khách hàng × 21 thuộc tính
- **Nhãn:** `Churn` (Yes / No)

---

## 🧠 Mô hình

| Mô hình | Vai trò | Lý do chọn |
|---|---|---|
| Logistic Regression | Baseline | Nhanh, dễ giải thích |
| Random Forest | Tối ưu | Độ chính xác cao, hỗ trợ Feature Importance |

---

## 📊 Chỉ số đánh giá

- **Accuracy** – Tổng tỷ lệ dự đoán đúng
- **F1-Score** – Cân bằng Precision & Recall (quan trọng với dữ liệu mất cân bằng)
- **Confusion Matrix** – Xem mô hình nhầm bao nhiêu trường hợp

---

## 🔮 Tính năng giao diện (app.py)

| Tab | Chức năng |
|---|---|
| 🏠 Tổng quan | Giới thiệu pipeline, mô hình |
| 📊 Khám phá dữ liệu | EDA: biểu đồ phân phối Churn, tenure, contract |
| 🤖 Kết quả mô hình | Confusion Matrix, Feature Importance, so sánh mô hình |
| 🔮 Dự báo cá nhân | Nhập thông tin khách hàng → xác suất Churn real-time |

---

## 📚 Tài liệu tham khảo

1. Jiawei Han et al., *Data Mining: Concepts and Techniques (3rd Ed.)*, Morgan Kaufmann
2. Aurélien Géron, *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow*, O'Reilly
3. Kaggle Dataset: https://www.kaggle.com/blastchar/telco-customer-churn
4. Scikit-learn Docs: https://scikit-learn.org/stable/supervised_learning.html
