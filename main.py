"""
Customer Churn Prediction - Main ML Pipeline
Đề tài: Xây dựng mô hình dự báo khách hàng rời bỏ dịch vụ viễn thông
Dataset: Telco Customer Churn (Kaggle)
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, f1_score, classification_report,
    confusion_matrix, ConfusionMatrixDisplay
)
import joblib

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
DATA_URL = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
DATA_PATH = "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
MODEL_DIR = "models"
PLOT_DIR = "plots"
RANDOM_STATE = 42

MINMAX_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]

# Cột dùng Label Encoding (binary yes/no)
LABEL_ENCODE_COLS = [
    "gender", "Partner", "Dependents", "PhoneService",
    "PaperlessBilling", "Churn"
]

# Cột dùng One-Hot Encoding (nhiều giá trị)
OHE_COLS = [
    "MultipleLines", "InternetService", "OnlineSecurity",
    "OnlineBackup", "DeviceProtection", "TechSupport",
    "StreamingTV", "StreamingMovies", "Contract", "PaymentMethod"
]

# ─────────────────────────────────────────────
# 1. LOAD DATA
# ─────────────────────────────────────────────
def load_data(path: str = DATA_PATH, url: str = DATA_URL) -> pd.DataFrame:
    """Tải dữ liệu từ file local hoặc URL dự phòng."""
    os.makedirs("data", exist_ok=True)
    if os.path.exists(path):
        df = pd.read_csv(path)
        print(f"[✔] Đã tải dữ liệu từ file local: {path}")
    else:
        print(f"[i] Không tìm thấy file local, đang tải từ URL...")
        df = pd.read_csv(url)
        df.to_csv(path, index=False)
        print(f"[✔] Đã lưu dữ liệu vào: {path}")
    return df


# ─────────────────────────────────────────────
# 2. EDA – KHÁM PHÁ DỮ LIỆU NHANH (Chương 1.1)
# ─────────────────────────────────────────────
def run_eda(df: pd.DataFrame) -> None:
    """In thông tin tổng quan về bộ dữ liệu."""
    print("\n" + "="*60)
    print("CHƯƠNG 1.1 – KHÁM PHÁ DỮ LIỆU (EDA)")
    print("="*60)
    print(f"\n• Kích thước: {df.shape[0]} dòng × {df.shape[1]} cột")
    print("\n• Kiểu dữ liệu:")
    print(df.dtypes.to_string())
    print(f"\n• Số giá trị thiếu mỗi cột:\n{df.isnull().sum()[df.isnull().sum() > 0]}")
    
    churn_counts = df["Churn"].value_counts()
    churn_pct = df["Churn"].value_counts(normalize=True) * 100
    print(f"\n• Tỷ lệ Churn:")
    print(f"  - Không rời bỏ (No) : {churn_counts.get('No', 0):>5} ({churn_pct.get('No', 0):.1f}%)")
    print(f"  - Rời bỏ     (Yes)  : {churn_counts.get('Yes', 0):>5} ({churn_pct.get('Yes', 0):.1f}%)")
    print(f"\n[i] Nhận xét: Dữ liệu mất cân bằng – lớp 'Yes' chiếm ~{churn_pct.get('Yes', 0):.1f}%\n")


# ─────────────────────────────────────────────
# 3. TIỀN XỬ LÝ (Chương 1.2 & 1.3)
# ─────────────────────────────────────────────
def preprocess(df: pd.DataFrame):
    """
    Làm sạch + mã hóa + chuẩn hóa dữ liệu.
    Trả về: X_train, X_test, y_train, y_test, feature_names, scaler
    """
    print("="*60)
    print("CHƯƠNG 1.2 & 1.3 – LÀM SẠCH & CHUYỂN ĐỔI DỮ LIỆU")
    print("="*60)

    df = df.copy()

    # Bỏ cột ID không có ý nghĩa dự báo
    df.drop(columns=["customerID"], inplace=True, errors="ignore")

    # Chuyển TotalCharges sang số (có dòng rỗng " ")
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    missing_before = df["TotalCharges"].isnull().sum()
    df["TotalCharges"].fillna(df["TotalCharges"].median(), inplace=True)
    print(f"\n• Xử lý Missing values: TotalCharges – {missing_before} dòng → điền bằng median")

    # Đảm bảo tất cả cột số không còn NaN
    for col in df.select_dtypes(include="number").columns:
        if df[col].isnull().any():
            df[col].fillna(df[col].median(), inplace=True)

    # Label Encoding (Yes/No → 1/0)
    le = LabelEncoder()
    for col in LABEL_ENCODE_COLS:
        if col in df.columns:
            df[col] = le.fit_transform(df[col].astype(str))
    print(f"• Label Encoding: {LABEL_ENCODE_COLS}")

    # One-Hot Encoding
    df = pd.get_dummies(df, columns=OHE_COLS, drop_first=True)
    print(f"• One-Hot Encoding: {OHE_COLS}")
    print(f"• Tổng số features sau encoding: {df.shape[1] - 1}")

    # Tách X, y
    X = df.drop(columns=["Churn"])
    y = df["Churn"]
    feature_names = X.columns.tolist()

    # Fill NaN lần cuối trước khi scale (đảm bảo không còn NaN nào sót)
    X = X.fillna(X.median(numeric_only=True))

    # MinMax Scaling cho các cột số liên tục
    scaler = MinMaxScaler()
    scale_cols = [c for c in MINMAX_COLS if c in X.columns]
    X[scale_cols] = scaler.fit_transform(X[scale_cols])
    print(f"• MinMaxScaler áp dụng cho: {scale_cols}")

    # Train-Test Split 80/20
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    print(f"\n• Phân chia dữ liệu (80/20):")
    print(f"  - Train: {X_train.shape[0]} mẫu")
    print(f"  - Test : {X_test.shape[0]} mẫu\n")

    return X_train, X_test, y_train, y_test, feature_names, scaler


# ─────────────────────────────────────────────
# 4. HUẤN LUYỆN MÔ HÌNH (Chương 2.2)
# ─────────────────────────────────────────────
def train_models(X_train, y_train):
    """Huấn luyện Logistic Regression và Random Forest."""
    print("="*60)
    print("CHƯƠNG 2.2 – HUẤN LUYỆN MÔ HÌNH")
    print("="*60)

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, random_state=RANDOM_STATE, class_weight="balanced"
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=100, random_state=RANDOM_STATE, class_weight="balanced"
        )
    }

    trained = {}
    for name, model in models.items():
        print(f"\n• Đang huấn luyện: {name} ...")
        model.fit(X_train, y_train)
        trained[name] = model
        print(f"  [✔] Hoàn thành!")

    return trained


# ─────────────────────────────────────────────
# 5. ĐÁNH GIÁ MÔ HÌNH (Chương 2.3)
# ─────────────────────────────────────────────
def evaluate_models(models: dict, X_test, y_test) -> pd.DataFrame:
    """In kết quả đánh giá và vẽ Confusion Matrix."""
    print("\n" + "="*60)
    print("CHƯƠNG 2.3 – ĐÁNH GIÁ VÀ SO SÁNH MÔ HÌNH")
    print("="*60)

    os.makedirs(PLOT_DIR, exist_ok=True)
    results = []

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Confusion Matrix – So sánh mô hình", fontsize=14, fontweight="bold")

    for idx, (name, model) in enumerate(models.items()):
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)

        results.append({"Mô hình": name, "Accuracy": acc, "F1-Score": f1})

        print(f"\n▶ {name}")
        print(f"   Accuracy : {acc:.4f}  ({acc*100:.2f}%)")
        print(f"   F1-Score : {f1:.4f}")
        print(f"\n{classification_report(y_test, y_pred, target_names=['No Churn', 'Churn'])}")

        # Confusion Matrix
        cm = confusion_matrix(y_test, y_pred)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["No Churn", "Churn"])
        disp.plot(ax=axes[idx], colorbar=False, cmap="Blues")
        axes[idx].set_title(f"{name}\nAcc={acc:.3f} | F1={f1:.3f}")

    plt.tight_layout()
    cm_path = os.path.join(PLOT_DIR, "confusion_matrix.png")
    plt.savefig(cm_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\n[✔] Đã lưu Confusion Matrix → {cm_path}")

    df_results = pd.DataFrame(results)
    print("\n• Bảng so sánh tổng hợp:")
    print(df_results.to_string(index=False))
    return df_results


# ─────────────────────────────────────────────
# 6. FEATURE IMPORTANCE (Chương 2.4)
# ─────────────────────────────────────────────
def plot_feature_importance(rf_model: RandomForestClassifier,
                            feature_names: list,
                            top_n: int = 10) -> list:
    """Trích xuất và vẽ top N đặc trưng quan trọng nhất từ Random Forest."""
    print("\n" + "="*60)
    print("CHƯƠNG 2.4 – ĐẶC TRƯNG QUAN TRỌNG (FEATURE IMPORTANCE)")
    print("="*60)

    importances = rf_model.feature_importances_
    fi = pd.Series(importances, index=feature_names).sort_values(ascending=False)
    top_features = fi.head(top_n)

    print(f"\n• Top {top_n} yếu tố ảnh hưởng nhiều nhất đến quyết định rời bỏ:")
    for i, (feat, score) in enumerate(top_features.items(), 1):
        print(f"  {i:>2}. {feat:<35} {score:.4f}")

    os.makedirs(PLOT_DIR, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = sns.color_palette("viridis_r", top_n)
    top_features.plot(kind="barh", ax=ax, color=colors)
    ax.set_xlabel("Mức độ quan trọng (Importance Score)")
    ax.set_title(f"Top {top_n} Feature Importance – Random Forest", fontweight="bold")
    ax.invert_yaxis()
    plt.tight_layout()
    fi_path = os.path.join(PLOT_DIR, "feature_importance.png")
    plt.savefig(fi_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[✔] Đã lưu biểu đồ Feature Importance → {fi_path}")

    return top_features.index.tolist()


# ─────────────────────────────────────────────
# 7. LƯU MÔ HÌNH
# ─────────────────────────────────────────────
def save_models(models: dict, scaler, feature_names: list) -> None:
    """Lưu model + scaler + feature list ra file."""
    os.makedirs(MODEL_DIR, exist_ok=True)
    for name, model in models.items():
        fname = name.lower().replace(" ", "_") + ".pkl"
        joblib.dump(model, os.path.join(MODEL_DIR, fname))
    joblib.dump(scaler, os.path.join(MODEL_DIR, "scaler.pkl"))
    joblib.dump(feature_names, os.path.join(MODEL_DIR, "feature_names.pkl"))
    print(f"\n[✔] Đã lưu models → thư mục '{MODEL_DIR}/'")


# ─────────────────────────────────────────────
# KẾT LUẬN TỰ ĐỘNG
# ─────────────────────────────────────────────
def print_conclusion(df_results: pd.DataFrame, top3: list) -> None:
    print("\n" + "="*60)
    print("KẾT LUẬN")
    print("="*60)
    best = df_results.loc[df_results["F1-Score"].idxmax()]
    print(f"\n• Mô hình tốt nhất theo F1-Score: **{best['Mô hình']}**")
    print(f"  Accuracy = {best['Accuracy']:.4f} | F1-Score = {best['F1-Score']:.4f}")
    print(f"\n• Top 3 yếu tố chính khiến khách hàng rời bỏ:")
    for i, feat in enumerate(top3[:3], 1):
        print(f"  {i}. {feat}")
    print("\n• Đề xuất cho doanh nghiệp viễn thông:")
    print("  - Tập trung chăm sóc nhóm khách hàng dùng hợp đồng ngắn hạn (Month-to-month)")
    print("  - Xem xét điều chỉnh gói cước MonthlyCharges cho nhóm có nguy cơ cao")
    print("  - Triển khai chương trình ưu đãi giữ chân cho khách hàng mới (<12 tháng)")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def main():
    print("\n" + "█"*60)
    print("  MÔ HÌNH DỰ BÁO KHÁCH HÀNG RỜI BỎ DỊCH VỤ VIỄN THÔNG")
    print("  Customer Churn Prediction – Telco Dataset")
    print("█"*60)

    # Bước 1: Load & EDA
    df = load_data()
    run_eda(df)

    # Bước 2: Tiền xử lý
    X_train, X_test, y_train, y_test, feature_names, scaler = preprocess(df)

    # Bước 3: Huấn luyện
    models = train_models(X_train, y_train)

    # Bước 4: Đánh giá
    df_results = evaluate_models(models, X_test, y_test)

    # Bước 5: Feature Importance
    top3 = plot_feature_importance(models["Random Forest"], feature_names, top_n=10)

    # Bước 6: Lưu model
    save_models(models, scaler, feature_names)

    # Kết luận
    print_conclusion(df_results, top3)

    print("\n" + "█"*60)
    print("  PIPELINE HOÀN TẤT! Chạy app.py để xem giao diện web.")
    print("  $ streamlit run app.py")
    print("█"*60 + "\n")


if __name__ == "__main__":
    main()
