"""
Customer Churn Prediction – Streamlit Web App
Chạy: streamlit run app.py
"""

import os
import io
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
import joblib
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, ConfusionMatrixDisplay

# ─── Import pipeline từ main.py ───
from main import (
    load_data, preprocess, train_models, evaluate_models,
    plot_feature_importance, save_models,
    MINMAX_COLS, LABEL_ENCODE_COLS, OHE_COLS,
    MODEL_DIR, PLOT_DIR
)

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────
# CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
    .main-title { font-size: 2.2rem; font-weight: 800; color: #1e3a5f; }
    .sub-title  { font-size: 1rem; color: #555; margin-bottom: 1.5rem; }
    .metric-box { background: #f0f6ff; border-left: 4px solid #2563eb;
                  padding: 1rem; border-radius: 8px; margin-bottom: 1rem; }
    .stButton > button { background-color: #2563eb; color: white;
                         border-radius: 8px; font-weight: 600; }
    .stButton > button:hover { background-color: #1d4ed8; }
    .section-header { font-size: 1.3rem; font-weight: 700;
                      color: #1e3a5f; border-bottom: 2px solid #2563eb;
                      padding-bottom: 0.3rem; margin: 1.5rem 0 1rem 0; }
    .highlight { background: #fef9c3; padding: 0.3rem 0.6rem;
                 border-radius: 4px; font-weight: 600; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# HELPER: tải model hoặc chạy training
# ─────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def get_data():
    return load_data()


def _clean_nan(X):
    """Đảm bảo không còn NaN trước khi đưa vào model."""
    import numpy as np
    X = X.copy()
    for col in X.columns:
        if X[col].isnull().any():
            fill = X[col].median()
            fill = 0 if (isinstance(fill, float) and np.isnan(fill)) else fill
            X[col] = X[col].fillna(fill)
    return X


@st.cache_resource(show_spinner=False)
def get_trained_pipeline():
    """Luôn train lại từ đầu để đảm bảo dùng pipeline mới nhất."""
    df = load_data()
    X_train, X_test, y_train, y_test, feature_names, scaler = preprocess(df)
    X_train = _clean_nan(X_train)
    X_test  = _clean_nan(X_test)
    models  = train_models(X_train, y_train)
    save_models(models, scaler, feature_names)
    return models, scaler, feature_names, (X_train, X_test, y_train, y_test)


@st.cache_data(show_spinner=False)
def get_split_data():
    df = load_data()
    X_train, X_test, y_train, y_test, feature_names, scaler = preprocess(df)
    X_train = _clean_nan(X_train)
    X_test  = _clean_nan(X_test)
    return X_train, X_test, y_train, y_test, feature_names, scaler


# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/antenna.png", width=72)
    st.title("📡 Churn Prediction")
    st.markdown("---")
    page = st.radio(
        "Chọn chức năng",
        ["🏠 Tổng quan", "📊 Khám phá dữ liệu", "🤖 Kết quả mô hình", "🔮 Dự báo cá nhân"]
    )
    st.markdown("---")
    st.caption("Đề tài: Dự báo khách hàng rời bỏ dịch vụ viễn thông")
    st.caption("Dataset: Telco Customer Churn – IBM / Kaggle")


# ─────────────────────────────────────────────
# PAGE 0: TỔNG QUAN
# ─────────────────────────────────────────────
if page == "🏠 Tổng quan":
    st.markdown('<p class="main-title">📡 Mô hình Dự báo Khách hàng Rời bỏ Dịch vụ</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-title">Customer Churn Prediction – Ngành Viễn thông</p>', unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)
    c1.metric("📂 Dataset", "Telco Customer Churn")
    c2.metric("🔢 Mẫu dữ liệu", "7,043 khách hàng")
    c3.metric("🎯 Mục tiêu", "Dự báo Churn (Yes/No)")

    st.markdown("---")
    st.markdown("### 🗺️ Sơ đồ quy trình")

    cols = st.columns(5)
    steps = [
        ("1️⃣", "Load Data", "Tải dữ liệu Telco từ Kaggle"),
        ("2️⃣", "EDA", "Khám phá, thống kê tỷ lệ Churn"),
        ("3️⃣", "Preprocessing", "Làm sạch, Encoding, Scaling"),
        ("4️⃣", "Training", "Logistic Regression & Random Forest"),
        ("5️⃣", "Evaluation", "Accuracy, F1-Score, Confusion Matrix"),
    ]
    for col, (num, title, desc) in zip(cols, steps):
        col.markdown(f"""
        <div class="metric-box">
            <div style="font-size:2rem;text-align:center">{num}</div>
            <div style="font-weight:700;text-align:center">{title}</div>
            <div style="font-size:0.8rem;color:#666;text-align:center">{desc}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### 📌 Mô hình sử dụng")
    col1, col2 = st.columns(2)
    with col1:
        st.info("**Logistic Regression** – Mô hình cơ sở (Baseline)\n\n✔ Tốc độ nhanh\n✔ Dễ giải thích kết quả\n✔ Phù hợp khi dữ liệu tuyến tính")
    with col2:
        st.success("**Random Forest** – Mô hình tối ưu\n\n✔ Xử lý tốt dữ liệu phi tuyến\n✔ Độ chính xác cao\n✔ Trích xuất Feature Importance")


# ─────────────────────────────────────────────
# PAGE 1: KHÁM PHÁ DỮ LIỆU (EDA)
# ─────────────────────────────────────────────
elif page == "📊 Khám phá dữ liệu":
    st.markdown('<p class="main-title">📊 Khám phá Dữ liệu (EDA)</p>', unsafe_allow_html=True)

    with st.spinner("Đang tải dữ liệu..."):
        df_raw = get_data()

    st.markdown('<p class="section-header">1.1 Thông tin tổng quan</p>', unsafe_allow_html=True)
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("📦 Tổng số dòng", f"{df_raw.shape[0]:,}")
    col2.metric("🏷️ Tổng số cột", df_raw.shape[1])
    churn_yes = (df_raw["Churn"] == "Yes").sum()
    col3.metric("⚠️ Khách hàng rời bỏ", f"{churn_yes:,}")
    col4.metric("📉 Tỷ lệ Churn", f"{churn_yes/len(df_raw)*100:.1f}%")

    st.markdown('<p class="section-header">Xem trước dữ liệu (5 dòng đầu)</p>', unsafe_allow_html=True)
    st.dataframe(df_raw.head(), use_container_width=True)

    st.markdown('<p class="section-header">Giá trị thiếu (Missing Values)</p>', unsafe_allow_html=True)
    missing = df_raw.isnull().sum()
    missing_df = pd.DataFrame({"Cột": missing.index, "Số lượng thiếu": missing.values})
    missing_df = missing_df[missing_df["Số lượng thiếu"] > 0]
    if missing_df.empty:
        st.success("✅ Không có giá trị thiếu trong dataset (sau khi TotalCharges được xử lý).")
    else:
        st.dataframe(missing_df)

    # Charts
    st.markdown('<p class="section-header">1.2 Phân phối nhãn Churn</p>', unsafe_allow_html=True)
    col1, col2 = st.columns(2)

    with col1:
        fig, ax = plt.subplots(figsize=(5, 4))
        churn_counts = df_raw["Churn"].value_counts()
        colors = ["#2563eb", "#ef4444"]
        wedges, texts, autotexts = ax.pie(
            churn_counts, labels=["Không rời (No)", "Rời bỏ (Yes)"],
            autopct="%1.1f%%", colors=colors, startangle=90,
            textprops={"fontsize": 11}
        )
        ax.set_title("Tỷ lệ Churn", fontweight="bold")
        st.pyplot(fig)

    with col2:
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.bar(["No Churn", "Churn"], churn_counts.values, color=colors, edgecolor="white", width=0.5)
        ax.set_ylabel("Số lượng khách hàng")
        ax.set_title("Phân bố nhãn Churn", fontweight="bold")
        for i, v in enumerate(churn_counts.values):
            ax.text(i, v + 30, str(v), ha="center", fontweight="bold")
        st.pyplot(fig)

    # Phân phối tenure
    st.markdown('<p class="section-header">Phân phối theo thời gian sử dụng (tenure)</p>', unsafe_allow_html=True)
    fig, ax = plt.subplots(figsize=(10, 4))
    for label, color in [("No", "#2563eb"), ("Yes", "#ef4444")]:
        subset = df_raw[df_raw["Churn"] == label]["tenure"]
        ax.hist(subset, bins=30, alpha=0.6, label=f"Churn={label}", color=color, edgecolor="white")
    ax.set_xlabel("Số tháng sử dụng (tenure)")
    ax.set_ylabel("Số khách hàng")
    ax.set_title("Phân phối tenure theo nhóm Churn", fontweight="bold")
    ax.legend()
    st.pyplot(fig)

    # Contract type vs Churn
    st.markdown('<p class="section-header">Loại hợp đồng vs Tỷ lệ Churn</p>', unsafe_allow_html=True)
    contract_churn = df_raw.groupby(["Contract", "Churn"]).size().unstack(fill_value=0)
    fig, ax = plt.subplots(figsize=(8, 4))
    contract_churn.plot(kind="bar", ax=ax, color=["#2563eb", "#ef4444"], edgecolor="white")
    ax.set_xlabel("Loại hợp đồng")
    ax.set_ylabel("Số khách hàng")
    ax.set_title("Loại hợp đồng theo nhóm Churn", fontweight="bold")
    ax.legend(["No Churn", "Churn"])
    ax.tick_params(axis="x", rotation=0)
    st.pyplot(fig)


# ─────────────────────────────────────────────
# PAGE 2: KẾT QUẢ MÔ HÌNH
# ─────────────────────────────────────────────
elif page == "🤖 Kết quả mô hình":
    st.markdown('<p class="main-title">🤖 Huấn luyện & Đánh giá Mô hình</p>', unsafe_allow_html=True)

    with st.spinner("Đang tải / huấn luyện mô hình..."):
        models, scaler, feature_names, _ = get_trained_pipeline()
        X_train, X_test, y_train, y_test, _, _ = get_split_data()

    st.success("✅ Mô hình đã sẵn sàng!")

    # Metrics
    st.markdown('<p class="section-header">2.3 Bảng so sánh kết quả</p>', unsafe_allow_html=True)
    rows = []
    for name, model in models.items():
        y_pred = model.predict(X_test)
        rows.append({
            "Mô hình": name,
            "Accuracy": f"{accuracy_score(y_test, y_pred):.4f}",
            "F1-Score": f"{f1_score(y_test, y_pred):.4f}",
        })
    df_res = pd.DataFrame(rows)
    st.dataframe(df_res.set_index("Mô hình"), use_container_width=True)

    # Confusion Matrix
    st.markdown('<p class="section-header">Confusion Matrix</p>', unsafe_allow_html=True)
    cols = st.columns(2)
    for idx, (name, model) in enumerate(models.items()):
        y_pred = model.predict(X_test)
        cm = confusion_matrix(y_test, y_pred)
        fig, ax = plt.subplots(figsize=(5, 4))
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["No Churn", "Churn"])
        disp.plot(ax=ax, colorbar=False, cmap="Blues")
        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        ax.set_title(f"{name}\nAcc={acc:.3f}  |  F1={f1:.3f}", fontweight="bold")
        cols[idx].pyplot(fig)

    # Feature Importance
    st.markdown('<p class="section-header">2.4 Feature Importance (Random Forest)</p>', unsafe_allow_html=True)
    rf = models["Random Forest"]
    importances = rf.feature_importances_
    fi = pd.Series(importances, index=feature_names).sort_values(ascending=False).head(10)

    fig, ax = plt.subplots(figsize=(10, 5))
    colors = sns.color_palette("viridis_r", 10)
    fi.plot(kind="barh", ax=ax, color=colors)
    ax.set_xlabel("Importance Score")
    ax.set_title("Top 10 Feature Importance – Random Forest", fontweight="bold")
    ax.invert_yaxis()
    plt.tight_layout()
    st.pyplot(fig)

    st.markdown("---")
    st.markdown("### 🏆 Kết luận")
    best_idx = df_res["F1-Score"].astype(float).idxmax()
    best_model = df_res.loc[best_idx, "Mô hình"]
    best_f1 = df_res.loc[best_idx, "F1-Score"]
    st.success(f"**Mô hình tốt nhất:** {best_model} với F1-Score = {best_f1}")
    st.info(f"""
    **Top 3 yếu tố khiến khách hàng rời bỏ:**
    1. **{fi.index[0]}** – ảnh hưởng nhiều nhất
    2. **{fi.index[1]}**
    3. **{fi.index[2]}**

    **Đề xuất:** Tập trung vào khách hàng có hợp đồng ngắn hạn (Month-to-month) và cước phí cao.
    """)


# ─────────────────────────────────────────────
# PAGE 3: DỰ BÁO CÁ NHÂN
# ─────────────────────────────────────────────
elif page == "🔮 Dự báo cá nhân":
    st.markdown('<p class="main-title">🔮 Dự báo Churn cho Khách hàng Mới</p>', unsafe_allow_html=True)
    st.markdown("Nhập thông tin khách hàng bên dưới để xem xác suất rời bỏ dịch vụ.")

    with st.spinner("Đang tải mô hình..."):
        models, scaler, feature_names, _ = get_trained_pipeline()
        df_raw = get_data()

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("**Thông tin cơ bản**")
        gender     = st.selectbox("Giới tính", ["Male", "Female"])
        senior     = st.selectbox("Cao tuổi (SeniorCitizen)", [0, 1])
        partner    = st.selectbox("Có vợ/chồng", ["Yes", "No"])
        dependents = st.selectbox("Có người phụ thuộc", ["Yes", "No"])
        tenure     = st.slider("Số tháng sử dụng (tenure)", 0, 72, 12)

    with col2:
        st.markdown("**Dịch vụ sử dụng**")
        phone_service    = st.selectbox("Dịch vụ điện thoại", ["Yes", "No"])
        multiple_lines   = st.selectbox("Nhiều đường line", ["Yes", "No", "No phone service"])
        internet_service = st.selectbox("Dịch vụ Internet", ["DSL", "Fiber optic", "No"])
        online_security  = st.selectbox("Bảo mật Online", ["Yes", "No", "No internet service"])
        online_backup    = st.selectbox("Sao lưu Online", ["Yes", "No", "No internet service"])
        device_protect   = st.selectbox("Bảo vệ thiết bị", ["Yes", "No", "No internet service"])
        tech_support     = st.selectbox("Hỗ trợ kỹ thuật", ["Yes", "No", "No internet service"])
        streaming_tv     = st.selectbox("Xem TV trực tuyến", ["Yes", "No", "No internet service"])
        streaming_movies = st.selectbox("Xem phim trực tuyến", ["Yes", "No", "No internet service"])

    with col3:
        st.markdown("**Thanh toán**")
        contract        = st.selectbox("Loại hợp đồng", ["Month-to-month", "One year", "Two year"])
        paperless       = st.selectbox("Hóa đơn điện tử", ["Yes", "No"])
        payment_method  = st.selectbox("Phương thức thanh toán", [
            "Electronic check", "Mailed check",
            "Bank transfer (automatic)", "Credit card (automatic)"
        ])
        monthly_charges = st.slider("Cước hàng tháng ($)", 18.0, 120.0, 65.0, step=0.5)
        total_charges   = st.number_input("Tổng cước đã nạp ($)", value=float(monthly_charges * tenure), step=10.0)
        model_choice    = st.radio("Chọn mô hình dự báo", ["Random Forest", "Logistic Regression"])

    if st.button("🔮 Dự báo ngay"):
        # Build raw input DataFrame
        raw = pd.DataFrame([{
            "gender": gender, "SeniorCitizen": senior,
            "Partner": partner, "Dependents": dependents,
            "tenure": tenure, "PhoneService": phone_service,
            "MultipleLines": multiple_lines, "InternetService": internet_service,
            "OnlineSecurity": online_security, "OnlineBackup": online_backup,
            "DeviceProtection": device_protect, "TechSupport": tech_support,
            "StreamingTV": streaming_tv, "StreamingMovies": streaming_movies,
            "Contract": contract, "PaperlessBilling": paperless,
            "PaymentMethod": payment_method,
            "MonthlyCharges": monthly_charges, "TotalCharges": total_charges,
            "Churn": "No"   # placeholder
        }])

        # Preprocess giống pipeline training
        le = LabelEncoder()
        for col in LABEL_ENCODE_COLS:
            if col in raw.columns:
                raw[col] = le.fit_transform(raw[col].astype(str))

        raw = pd.get_dummies(raw, columns=OHE_COLS, drop_first=True)

        # Align với feature_names
        raw_aligned = raw.reindex(columns=feature_names, fill_value=0)

        # Scale
        scale_cols = [c for c in MINMAX_COLS if c in raw_aligned.columns and c != "Churn"]
        raw_aligned[scale_cols] = scaler.transform(raw_aligned[scale_cols])

        # Bỏ cột Churn nếu còn sót
        if "Churn" in raw_aligned.columns:
            raw_aligned = raw_aligned.drop(columns=["Churn"])
        raw_aligned = raw_aligned.reindex(columns=feature_names, fill_value=0)

        # Predict
        model = models[model_choice]
        prob  = model.predict_proba(raw_aligned)[0][1]
        label = "Rời bỏ ⚠️" if prob >= 0.5 else "Ở lại ✅"

        st.markdown("---")
        st.markdown("### 🎯 Kết quả dự báo")
        risk_col, detail_col = st.columns([1, 2])

        with risk_col:
            color = "#ef4444" if prob >= 0.5 else "#22c55e"
            st.markdown(f"""
            <div style="background:{color};border-radius:12px;padding:2rem;text-align:center;color:white">
                <div style="font-size:2.5rem;font-weight:800">{label}</div>
                <div style="font-size:1.8rem;font-weight:700">{prob*100:.1f}%</div>
                <div>xác suất rời bỏ</div>
            </div>""", unsafe_allow_html=True)

        with detail_col:
            fig, ax = plt.subplots(figsize=(5, 1.5))
            ax.barh([""], [prob], color="#ef4444", height=0.4)
            ax.barh([""], [1 - prob], left=[prob], color="#22c55e", height=0.4)
            ax.set_xlim(0, 1)
            ax.axvline(0.5, color="black", linestyle="--", linewidth=1)
            ax.set_xlabel("Xác suất")
            ax.set_title(f"Mô hình: {model_choice}", fontweight="bold")
            for spine in ax.spines.values():
                spine.set_visible(False)
            ax.tick_params(left=False, labelleft=False)
            st.pyplot(fig)

            if prob >= 0.7:
                st.error("🔴 **Nguy cơ cao** – Nên liên hệ chăm sóc khách hàng ngay.")
            elif prob >= 0.5:
                st.warning("🟡 **Nguy cơ trung bình** – Cần theo dõi và có biện pháp giữ chân.")
            else:
                st.success("🟢 **Nguy cơ thấp** – Khách hàng ổn định.")
