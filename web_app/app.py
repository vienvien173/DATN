from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Credit Risk & Scoring",
    layout="wide",
    initial_sidebar_state="expanded"
)

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from database.repository import (
    save_prediction,
    save_batch_predictions,
    get_prediction_history,
    get_model_id,
)

MODELS_DIR = ROOT / "models"
DATA_DIR = ROOT / "dataset" / "processed"
DEMO_DIR = ROOT / "dataset" / "demo"

LOCAL_DATA = DATA_DIR / "application_features.csv"
DEMO_DATA = DEMO_DIR / "application_demo.csv"

IS_DEMO = not LOCAL_DATA.exists()
DATA_FILE = DEMO_DATA if IS_DEMO else LOCAL_DATA

# ============================================================
# STYLING – High Contrast Teal Theme
# ============================================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

:root {
    --ink: #0f172a;
    --muted: #475569;
    --line: #e2e8f0;
    --accent: #0f766e;
    --accent-hover: #0d5c56;
    --bg: #f8fafc;
    --card: #ffffff;
    --sidebar-bg: #0b1929;
}

html, body, [class*="css"] {
    font-family: "Inter", "Segoe UI", system-ui, sans-serif;
}

.stApp {
    background: var(--bg);
    color: var(--ink);
}

[data-testid="stAppViewContainer"] > .main {
    background: var(--bg);
}

.block-container {
    max-width: 1140px;
    padding-top: 1.5rem;
    padding-bottom: 3rem;
}

/* Typography */
h1 {
    font-size: 1.8rem !important;
    font-weight: 700 !important;
    letter-spacing: -0.03em !important;
    color: var(--ink) !important;
    margin-bottom: 0.2rem !important;
}

h2, h3 {
    color: #1e293b !important;
    font-weight: 600 !important;
}

h3 {
    font-size: 1.1rem !important;
    margin-top: 1.5rem !important;
}

p, label {
    color: var(--muted);
    line-height: 1.5;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: var(--sidebar-bg) !important;
    border-right: 1px solid #13253a;
}

[data-testid="stSidebar"] * {
    color: #cbd5e1 !important;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label {
    font-weight: 500;
    font-size: 0.92rem;
}

[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] {
    gap: 0.3rem;
}

[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] label {
    padding: 0.6rem 0.8rem;
    border-radius: 8px;
    transition: all 0.15s ease;
}

[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] label:has(input:checked) {
    background: #134e4a;
    border-left: 3px solid #2dd4bf;
    color: #ffffff !important;
}

[data-testid="stSidebar"] hr {
    border-color: #1e293b;
}

/* Metric cards */
[data-testid="stMetric"] {
    background: var(--card);
    border: 1px solid var(--line);
    border-radius: 10px;
    padding: 1.1rem 1.2rem;
    box-shadow: 0 1px 2px rgba(0,0,0,0.04);
}

[data-testid="stMetricLabel"] {
    color: #64748b !important;
    font-weight: 500;
    font-size: 0.8rem;
    text-transform: uppercase;
    letter-spacing: 0.03em;
}

[data-testid="stMetricValue"] {
    color: #0f172a !important;
    font-weight: 700;
    font-size: 1.5rem !important;
}

/* Dataframe */
[data-testid="stDataFrame"] {
    border: 1px solid var(--line);
    border-radius: 10px;
    overflow: hidden;
}

/* Buttons */
.stButton > button[kind="primary"],
.stDownloadButton > button[kind="primary"] {
    background: var(--accent);
    border: 1px solid var(--accent);
    color: white;
    border-radius: 8px;
    font-weight: 600;
    min-height: 2.7rem;
    box-shadow: 0 2px 5px rgba(15, 118, 110, 0.2);
    transition: all 0.15s ease;
}

.stButton > button[kind="primary"]:hover,
.stDownloadButton > button[kind="primary"]:hover {
    background: var(--accent-hover);
    border-color: var(--accent-hover);
}

.stButton > button,
.stDownloadButton > button {
    border-radius: 8px;
    font-weight: 500;
}

/* Other */
[data-testid="stFileUploader"],
[data-testid="stAlert"],
[data-testid="stExpander"] {
    border-radius: 10px;
}

hr {
    border-color: var(--line) !important;
}

/* Custom */
.section-kicker {
    font-size: 0.68rem;
    letter-spacing: 0.14em;
    font-weight: 700;
    text-transform: uppercase;
    color: #64748b;
    margin-bottom: 0.25rem;
}

.sidebar-brand {
    font-size: 1.3rem;
    font-weight: 700;
    color: #ffffff;
}

.sidebar-sub {
    font-size: 0.7rem;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: #94a3b8;
    margin-top: 0.15rem;
}

.sidebar-footer {
    font-size: 0.74rem;
    color: #94a3b8;
    line-height: 1.5;
    margin-top: 1rem;
}

.model-box {
    background: #0f2a2a;
    border: 1px solid #1e3a3a;
    border-radius: 9px;
    padding: 0.85rem 1rem;
    margin: 0.6rem 0 0.2rem 0;
    font-size: 0.86rem;
    line-height: 1.5;
}

.page-header {
    border-bottom: 1px solid var(--line);
    padding-bottom: 0.9rem;
    margin-bottom: 1.4rem;
}

/* Progress bar */
.stProgress > div > div {
    background-color: var(--accent) !important;
    border-radius: 6px;
}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_models():
    return (
        joblib.load(MODELS_DIR / "best_model.joblib"),
        joblib.load(MODELS_DIR / "model_config.joblib"),
        joblib.load(MODELS_DIR / "credit_scoring_config.joblib"),
    )


@st.cache_data
def load_data():
    return pd.read_csv(DATA_FILE, low_memory=False)


try:
    model, config, scoring_config = load_models()
    FEATURES = list(config["features"])
    CAT_FEATURES = list(config["cat_features"])
    THRESHOLD = float(config["threshold"])
    CUTOFFS = np.asarray(scoring_config["cutoffs"], dtype=float)
    N_GROUPS = len(CUTOFFS) + 1

    if not FEATURES or len(FEATURES) != len(set(FEATURES)):
        raise ValueError("Danh sách đặc trưng rỗng hoặc trùng")
    if not set(CAT_FEATURES).issubset(FEATURES):
        raise ValueError("Đặc trưng phân loại không nằm trong FEATURES")
    if not 0 < THRESHOLD < 1:
        raise ValueError("Ngưỡng phân loại không hợp lệ")
    if scoring_config.get("method") != "log_odds":
        raise ValueError("Phương pháp Credit Score không phải log_odds")
    if scoring_config["model_name"] != config["model_name"]:
        raise ValueError("Tên mô hình không khớp")
    if not np.isclose(float(scoring_config["threshold"]), THRESHOLD):
        raise ValueError("Ngưỡng phân loại không khớp")
    if float(scoring_config["base_odds"]) <= 0 or float(scoring_config["pdo"]) <= 0:
        raise ValueError("Base odds hoặc PDO không hợp lệ")
    if not 0 < float(scoring_config["eps"]) < 0.5:
        raise ValueError("EPS không hợp lệ")
    if not np.isfinite(CUTOFFS).all() or np.any(np.diff(CUTOFFS) <= 0):
        raise ValueError("Ngưỡng nhóm điểm không hợp lệ")
    if int(scoring_config.get("n_groups", N_GROUPS)) != N_GROUPS:
        raise ValueError("Số nhóm điểm không khớp")

except Exception as exc:
    st.error(f"Không thể tải mô hình hoặc cấu hình: {exc}")
    st.stop()


def calculate_credit_score(probability):
    p = float(probability)
    if not np.isfinite(p) or not 0 <= p <= 1:
        raise ValueError("Xác suất không hợp lệ")
    p = float(np.clip(p, float(scoring_config["eps"]), 1 - float(scoring_config["eps"])))
    factor = float(scoring_config["pdo"]) / np.log(2)
    score = float(scoring_config["base_score"]) + factor * np.log(
        ((1 - p) / p) / float(scoring_config["base_odds"])
    )
    return int(np.rint(score))


def get_score_group(score):
    return int(np.searchsorted(CUTOFFS, score, side="left") + 1)


def prepare_input(customer):
    x = customer[FEATURES].copy()
    missing = config.get("categorical_missing_value", "Missing")
    for col in CAT_FEATURES:
        x[col] = x[col].fillna(missing).astype(str)
    return x


def show_probability_chart(probability):
    st.markdown("**Xác suất dự báo so với ngưỡng**")
    st.progress(float(np.clip(probability, 0, 1)))
    st.write(f"PD = **{probability:.2%}** · Ngưỡng = **{THRESHOLD:.0%}**")


def show_score_chart(score, group):
    st.markdown("**Vị trí Credit Score theo nhóm**")
    labels = []
    for i in range(N_GROUPS):
        lower = "-∞" if i == 0 else f">{CUTOFFS[i - 1]:g}"
        upper = "+∞" if i == N_GROUPS - 1 else f"≤{CUTOFFS[i]:g}"
        labels.append(f"Nhóm {i + 1}: {lower} đến {upper}")

    with st.expander("Chi tiết ngưỡng nhóm điểm"):
        st.dataframe(
            pd.DataFrame({
                "Nhóm": labels,
                "Điểm khách hàng": [score if i + 1 == group else None for i in range(N_GROUPS)],
                "Trạng thái": ["Hiện tại" if i + 1 == group else "" for i in range(N_GROUPS)],
            }),
            hide_index=True,
            use_container_width=True,
        )


# ============================================================
# SIDEBAR
# ============================================================
with st.sidebar:
    if IS_DEMO:
        st.info(
            "Chế độ demo: sử dụng 100 khách hàng giả lập. "
            "Mã khách hàng từ 900001 đến 900100."
        )
    st.markdown(
        '<div class="sidebar-brand">CREDIT RISK</div>'
        '<div class="sidebar-sub">Risk analytics workspace</div>',
        unsafe_allow_html=True,
    )
    st.divider()

    page = st.radio(
        "Điều hướng",
        [
            "Dự báo khách hàng",
            "Mô phỏng kịch bản",
            "Dự báo hàng loạt",
            "Lịch sử dự báo",
        ],
        label_visibility="collapsed",
    )

    st.divider()

    st.caption("MÔ HÌNH ĐANG SỬ DỤNG")
    st.markdown(
        f"""
        <div class="model-box">
            <strong>{config['model_name']}</strong><br>
            {len(FEATURES)} đặc trưng<br>
            Ngưỡng: <strong>{THRESHOLD:.0%}</strong>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="sidebar-footer">'
        "Công cụ nghiên cứu. Kết quả không thay thế thẩm định tín dụng."
        "</div>",
        unsafe_allow_html=True,
    )


# ============================================================
# PAGE 1: DỰ BÁO KHÁCH HÀNG
# ============================================================
if page == "Dự báo khách hàng":
    st.markdown('<div class="section-kicker">01  ·  DỰ BÁO</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-header">', unsafe_allow_html=True)
    st.title("Phân tích rủi ro khách hàng")
    st.markdown('</div>', unsafe_allow_html=True)

    try:
        df = load_data()
        missing_cols = [c for c in ["SK_ID_CURR", *FEATURES] if c not in df.columns]
        if missing_cols:
            raise ValueError(f"Thiếu cột: {missing_cols}")
        if df["SK_ID_CURR"].isna().any() or df["SK_ID_CURR"].duplicated().any():
            raise ValueError("SK_ID_CURR bị thiếu hoặc trùng")
    except Exception as exc:
        st.error(f"Không thể tải dữ liệu khách hàng: {exc}")
        st.stop()

    st.subheader("1. Tra cứu khách hàng")
    customer_id = st.number_input(
    "Mã khách hàng (SK_ID_CURR)",
    min_value=0,
    step=1,
    value=None,
    placeholder="Ví dụ: 900001" if IS_DEMO else "Ví dụ: 100009",
    key="single_id",
    )

    if customer_id is None:
        st.info("Nhập mã khách hàng để xem thông tin và thực hiện dự báo.")
    else:
        customer = df.loc[df["SK_ID_CURR"] == customer_id].copy()
        if customer.empty:
            st.warning("Không tìm thấy mã khách hàng.")
        else:
            st.success(f"Đã tìm thấy khách hàng #{customer_id}")

            cols = [
                "SK_ID_CURR", "AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY",
                "NAME_INCOME_TYPE", "NAME_EDUCATION_TYPE",
            ]
            cols = [c for c in cols if c in customer.columns]
            st.dataframe(
                customer[cols].T.rename(columns={customer.index[0]: "Giá trị"}),
                use_container_width=True,
            )

            st.subheader("2. Dự báo và Credit Score")
            if st.button("Phân tích khách hàng", type="primary", use_container_width=True):
                try:
                    x = prepare_input(customer)
                    probability = float(model.predict_proba(x)[0, 1])
                    score = calculate_credit_score(probability)
                    group = get_score_group(score)
                except Exception as exc:
                    st.error(f"Lỗi dự báo: {exc}")
                else:
                    prediction = int(probability >= THRESHOLD)
                    try:
                        record_id = save_prediction(
                            customer_id=str(customer_id),
                            model_id=get_model_id(config["model_name"], THRESHOLD),
                            prediction_type="single",
                            risk_probability=probability,
                            predicted_target=prediction,
                            credit_score=score,
                            score_group=group,
                        )
                        st.success(f"Đã lưu lịch sử #{record_id}")
                    except Exception as db_exc:
                        st.warning(f"Dự báo thành công nhưng chưa lưu được lịch sử: {db_exc}")

                    st.divider()
                    st.subheader("Kết quả đánh giá")

                    a, b, c, d = st.columns(4)
                    a.metric("Xác suất rủi ro", f"{probability:.2%}")
                    b.metric("Credit Score", f"{score}")
                    c.metric("Nhóm điểm", f"{group}/{N_GROUPS}")
                    d.metric("Phân loại", "Rủi ro cao" if prediction else "Rủi ro thấp")

                    if prediction:
                        st.warning(f"Xác suất {probability:.2%} ≥ ngưỡng {THRESHOLD:.0%}")
                    else:
                        st.success(f"Xác suất {probability:.2%} < ngưỡng {THRESHOLD:.0%}")

                    show_probability_chart(probability)
                    show_score_chart(score, group)

                    with st.expander(f"Xem {len(FEATURES)} đặc trưng đầu vào"):
                        st.dataframe(
                            x.T.rename(columns={x.index[0]: "Giá trị"}),
                            use_container_width=True,
                        )


# ============================================================
# PAGE 2: MÔ PHỎNG KỊCH BẢN
# ============================================================
elif page == "Mô phỏng kịch bản":
    st.markdown('<div class="section-kicker">02  ·  MÔ PHỎNG</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-header">', unsafe_allow_html=True)
    st.title("Phân tích kịch bản")
    st.markdown('</div>', unsafe_allow_html=True)

    st.info("Phân tích giả định, không chứng minh quan hệ nhân quả.")

    try:
        df = load_data()
        required_cols = ["SK_ID_CURR", *FEATURES]
        missing_cols = [c for c in required_cols if c not in df.columns]
        if missing_cols:
            raise ValueError(f"Thiếu cột: {missing_cols}")
        if df["SK_ID_CURR"].isna().any() or df["SK_ID_CURR"].duplicated().any():
            raise ValueError("SK_ID_CURR thiếu hoặc trùng")
    except Exception as exc:
        st.error(f"Không thể tải dữ liệu: {exc}")
        st.stop()

    customer_id = st.number_input(
        "Mã khách hàng (SK_ID_CURR)",
        min_value=0,
        step=1,
        value=None,
        placeholder="Ví dụ: 100009",
        key="scenario_id",
    )
    if customer_id is None:
        st.info("Nhập mã khách hàng để bắt đầu.")
        st.stop()

    customer = df.loc[df["SK_ID_CURR"] == customer_id].copy()
    if customer.empty:
        st.warning("Không tìm thấy khách hàng.")
        st.stop()

    editable = ["AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY"]
    labels = {
        "AMT_INCOME_TOTAL": "Thu nhập",
        "AMT_CREDIT": "Số tiền vay",
        "AMT_ANNUITY": "Khoản thanh toán định kỳ",
    }
    if any(c not in FEATURES or c not in customer.columns for c in editable):
        st.error("Mô hình không có đủ ba biến cần mô phỏng.")
        st.stop()

    initial = {c: float(customer.iloc[0][c]) for c in editable}
    if any(not np.isfinite(v) or v <= 0 for v in initial.values()):
        st.error("Thông tin tài chính gốc thiếu hoặc không hợp lệ.")
        st.stop()

    def make_scenario(values):
        x = prepare_input(customer)
        income, credit, annuity = (float(values[c]) for c in editable)
        if any(not np.isfinite(v) or v <= 0 for v in (income, credit, annuity)):
            raise ValueError("Các giá trị tài chính phải lớn hơn 0 và hữu hạn.")
        for c in editable:
            x[c] = float(values[c])
        ratios = {
            "ANNUITY_INCOME_RATIO": annuity / income,
            "CREDIT_INCOME_RATIO": credit / income,
            "ANNUITY_CREDIT_RATIO": annuity / credit,
        }
        for c, v in ratios.items():
            if c in FEATURES:
                x.loc[:, c] = v
        if "INCOME_PER_PERSON" in FEATURES:
            if "CNT_FAM_MEMBERS" not in customer.columns:
                raise ValueError("Thiếu CNT_FAM_MEMBERS.")
            members = float(customer.iloc[0]["CNT_FAM_MEMBERS"])
            if not np.isfinite(members) or members <= 0:
                raise ValueError("CNT_FAM_MEMBERS không hợp lệ.")
            x.loc[:, "INCOME_PER_PERSON"] = income / members
        if "CREDIT_GOODS_RATIO" in FEATURES:
            if "AMT_GOODS_PRICE" not in customer.columns:
                raise ValueError("Thiếu AMT_GOODS_PRICE.")
            goods = float(customer.iloc[0]["AMT_GOODS_PRICE"])
            if not np.isfinite(goods) or goods <= 0:
                raise ValueError("AMT_GOODS_PRICE không hợp lệ.")
            x.loc[:, "CREDIT_GOODS_RATIO"] = credit / goods
        return x

    st.subheader("1. Điều chỉnh tham số")
    ranges = {c: (max(0.01, v * 0.5), v * 1.5) for c, v in initial.items()}
    values = {}
    for c in editable:
        lo, hi = ranges[c]
        if hi <= lo:
            hi = lo + 1.0
        values[c] = st.slider(
            f"{labels[c]} ({c})",
            min_value=float(lo),
            max_value=float(hi),
            value=float(initial[c]),
            key=f"sensitivity_{customer_id}_{c}",
            format="%.2f",
        )

    try:
        x_original = make_scenario(initial)
        x_selected = make_scenario(values)
        p_before, p_after = model.predict_proba(
            pd.concat([x_original, x_selected], ignore_index=True)
        )[:, 1]
        p_before, p_after = float(p_before), float(p_after)
        if not np.isfinite([p_before, p_after]).all():
            raise ValueError("Xác suất không hợp lệ.")
        score_before = calculate_credit_score(p_before)
        score_after = calculate_credit_score(p_after)
        group_before = get_score_group(score_before)
        group_after = get_score_group(score_after)
    except Exception as exc:
        st.error(f"Không thể mô phỏng: {exc}")
        st.stop()

    st.subheader("2. Kết quả cập nhật")
    a, b, c, d = st.columns(4)
    a.metric(
        "Xác suất TARGET = 1",
        f"{p_after:.2%}",
        f"{(p_after - p_before) * 100:+.2f} điểm %",
        delta_color="inverse",
    )
    b.metric("Credit Score", str(score_after), f"{score_after - score_before:+d}")
    c.metric("Nhóm điểm", f"{group_after}/{N_GROUPS}")
    d.metric("Phân loại", "Rủi ro cao" if p_after >= THRESHOLD else "Rủi ro thấp")

    import plotly.graph_objects as go

    # High contrast bar chart
    fig_compare = go.Figure()
    fig_compare.add_trace(
        go.Bar(
            x=["Ban đầu", "Đang chọn"],
            y=[p_before * 100, p_after * 100],
            marker_color=["#64748b", "#0f766e"],
            name="Xác suất",
            text=[f"{p_before*100:.2f}%", f"{p_after*100:.2f}%"],
            textposition="outside",
            textfont=dict(size=13, color="#0f172a"),
        )
    )
    fig_compare.add_hline(
        y=THRESHOLD * 100,
        line_dash="dash",
        line_color="#b45309",
        line_width=2,
        annotation_text=f"Ngưỡng {THRESHOLD:.0%}",
        annotation_font_color="#b45309",
    )
    fig_compare.update_layout(
        title=dict(text="So sánh xác suất rủi ro", font=dict(size=16, color="#0f172a")),
        yaxis_title="Xác suất (%)",
        showlegend=False,
        height=340,
        margin=dict(l=40, r=30, t=60, b=40),
        template="plotly_white",
        paper_bgcolor="#ffffff",
        plot_bgcolor="#f8fafc",
        font=dict(family="Inter, Segoe UI, Arial", color="#1e293b", size=13),
        bargap=0.4,
    )
    fig_compare.update_yaxes(
        gridcolor="#cbd5e1",
        zeroline=False,
        tickfont=dict(color="#334155"),
        title_font=dict(color="#334155"),
    )
    fig_compare.update_xaxes(
        tickfont=dict(color="#334155", size=13),
    )
    st.plotly_chart(fig_compare, use_container_width=True)

    st.subheader("3. Đường phân tích độ nhạy")

    try:
        for feature in editable:
            center = float(values[feature])
            grid = np.linspace(max(0.01, center * 0.5), center * 1.5, 31)
            rows = []
            for point in grid:
                candidate = dict(values)
                candidate[feature] = float(point)
                rows.append(make_scenario(candidate))
            x_grid = pd.concat(rows, ignore_index=True)
            p_grid = np.asarray(model.predict_proba(x_grid)[:, 1], dtype=float)
            if not np.isfinite(p_grid).all():
                raise ValueError(f"Dự báo không hợp lệ cho {feature}")

            fig = go.Figure()
            fig.add_trace(
                go.Scatter(
                    x=grid,
                    y=p_grid * 100,
                    mode="lines+markers",
                    name="Xác suất dự báo",
                    line=dict(color="#0f766e", width=3),
                    marker=dict(size=5, color="#0f766e"),
                    hovertemplate="%{x:,.0f}<br>PD: %{y:.2f}%<extra></extra>",
                )
            )
            fig.add_hline(
                y=THRESHOLD * 100,
                line_dash="dash",
                line_color="#b45309",
                line_width=2,
                annotation_text=f"Ngưỡng {THRESHOLD:.0%}",
                annotation_font_color="#b45309",
            )
            fig.add_vline(
                x=center,
                line_dash="dot",
                line_color="#64748b",
                line_width=1.5,
            )
            fig.add_trace(
                go.Scatter(
                    x=[center],
                    y=[p_after * 100],
                    mode="markers",
                    marker=dict(color="#b45309", size=12, line=dict(width=2, color="#fff")),
                    name="Giá trị đang chọn",
                )
            )
            fig.update_layout(
                title=dict(
                    text=f"Độ nhạy theo {labels[feature]}",
                    font=dict(size=15, color="#0f172a")
                ),
                xaxis_title=labels[feature],
                yaxis_title="Xác suất TARGET = 1 (%)",
                height=360,
                margin=dict(l=40, r=30, t=60, b=50),
                legend=dict(orientation="h", y=-0.22, font=dict(size=12)),
                template="plotly_white",
                paper_bgcolor="#ffffff",
                plot_bgcolor="#f8fafc",
                font=dict(family="Inter, Segoe UI, Arial", color="#1e293b", size=13),
                hovermode="x unified",
            )
            fig.update_yaxes(
                gridcolor="#cbd5e1",
                zeroline=False,
                tickfont=dict(color="#334155"),
                title_font=dict(color="#334155"),
            )
            fig.update_xaxes(
                gridcolor="#e2e8f0",
                tickfont=dict(color="#334155"),
                title_font=dict(color="#334155"),
            )
            st.plotly_chart(fig, use_container_width=True, key=f"chart_{feature}")
    except Exception as exc:
        st.error(f"Không thể vẽ đường độ nhạy: {exc}")

    st.subheader("4. So sánh thông tin tài chính")
    st.dataframe(
        pd.DataFrame({
            "Thông tin": [labels[c] for c in editable],
            "Ban đầu": [initial[c] for c in editable],
            "Đang chọn": [values[c] for c in editable],
        }),
        hide_index=True,
        use_container_width=True,
    )

    if st.button("Lưu kịch bản đang chọn vào lịch sử", use_container_width=True):
        try:
            record_id = save_prediction(
                customer_id=str(customer_id),
                model_id=get_model_id(config["model_name"], THRESHOLD),
                prediction_type="scenario",
                risk_probability=p_after,
                predicted_target=int(p_after >= THRESHOLD),
                credit_score=score_after,
                score_group=group_after,
            )
            st.success(f"Đã lưu kịch bản #{record_id}")
        except Exception as db_exc:
            st.error(f"Không lưu được kịch bản: {db_exc}")


# ============================================================
# PAGE 3: DỰ BÁO HÀNG LOẠT
# ============================================================
elif page == "Dự báo hàng loạt":
    st.markdown('<div class="section-kicker">03  ·  XỬ LÝ HÀNG LOẠT</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-header">', unsafe_allow_html=True)
    st.title("Dự báo hàng loạt")
    st.markdown('</div>', unsafe_allow_html=True)

    MAX_ROWS = 10000
    BATCH_SIZE = 1000
    REQUIRED = list(FEATURES)

    st.subheader("1. Chuẩn bị file CSV")
    st.write(f"Mô hình yêu cầu **{len(REQUIRED)} đặc trưng**. SK_ID_CURR là tùy chọn.")

    template_columns = ["SK_ID_CURR", *REQUIRED]
    template_csv = pd.DataFrame(columns=template_columns).to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        "Tải mẫu CSV (chỉ có tên cột)",
        data=template_csv,
        file_name="credit_risk_template.csv",
        mime="text/csv",
    )

    demo_batch_file = DEMO_DIR / "test_batch_demo.csv"

    if demo_batch_file.exists():
        st.download_button(
            "Tải dữ liệu kiểm thử (20 khách hàng giả lập)",
            data=demo_batch_file.read_bytes(),
            file_name="test_batch_demo.csv",
            mime="text/csv",
        )

    with st.expander("Xem danh sách đặc trưng bắt buộc"):
        st.dataframe(
            pd.DataFrame({
                "Đặc trưng": REQUIRED,
                "Loại": ["Phân loại" if c in CAT_FEATURES else "Số" for c in REQUIRED],
            }),
            hide_index=True,
            use_container_width=True,
        )

    uploaded = st.file_uploader("Chọn file CSV đã xử lý", type=["csv"], key="batch_csv")

    if uploaded is not None:
        try:
            import hashlib

            upload_hash = hashlib.sha256(uploaded.getvalue()).hexdigest()
            if st.session_state.get("batch_file_hash") != upload_hash:
                st.session_state.pop("batch_result", None)
                st.session_state.pop("batch_file_name", None)
                st.session_state.pop("batch_save_status", None)
                st.session_state["batch_file_hash"] = upload_hash

            batch_df = pd.read_csv(
                uploaded, low_memory=False, dtype={"SK_ID_CURR": "string"}
            )

            if batch_df.empty:
                raise ValueError("CSV không có dòng dữ liệu.")
            if len(batch_df) > MAX_ROWS:
                raise ValueError(f"Giới hạn {MAX_ROWS:,} khách hàng mỗi lần tải.")
            if not batch_df.columns.is_unique:
                raise ValueError("CSV có tên cột trùng nhau.")

            missing_features = [c for c in REQUIRED if c not in batch_df.columns]
            if missing_features:
                raise ValueError(f"Thiếu {len(missing_features)} đặc trưng: {missing_features}")

            if "SK_ID_CURR" in batch_df.columns:
                ids = batch_df["SK_ID_CURR"].astype("string").str.strip()
                if ids.isna().any() or ids.eq("").any():
                    raise ValueError("SK_ID_CURR có giá trị trống.")
                if ids.duplicated().any():
                    raise ValueError("SK_ID_CURR bị trùng trong file.")
            else:
                ids = pd.Series(
                    [f"ROW_{i + 1}" for i in range(len(batch_df))], dtype="string"
                )
                st.warning("CSV không có SK_ID_CURR; hệ thống tạo mã ROW_1, ROW_2, ...")

            x_batch = batch_df[REQUIRED].copy()
            numerical = [c for c in REQUIRED if c not in CAT_FEATURES]

            for c in numerical:
                original = x_batch[c]
                converted = pd.to_numeric(original, errors="coerce")
                invalid = original.notna() & converted.isna()
                if invalid.any():
                    raise ValueError(
                        f"Cột số {c} chứa {int(invalid.sum())} giá trị không hợp lệ."
                    )
                converted = converted.replace([np.inf, -np.inf], np.nan)
                x_batch[c] = converted

            missing_label = config.get("categorical_missing_value", "Missing")
            for c in CAT_FEATURES:
                x_batch[c] = x_batch[c].fillna(missing_label).astype(str)

            st.success(f"CSV hợp lệ: {len(batch_df):,} khách hàng, {len(REQUIRED)} đặc trưng.")
            st.dataframe(batch_df.head(5), use_container_width=True)

        except Exception as exc:
            st.error(f"Không thể sử dụng CSV: {exc}")
        else:
            st.subheader("2. Chạy dự báo hàng loạt")
            if st.button(
                "Dự báo và tính Credit Score", type="primary", use_container_width=True
            ):
                try:
                    all_probabilities = []
                    with st.spinner("Đang dự báo..."):
                        for start in range(0, len(x_batch), BATCH_SIZE):
                            chunk = x_batch.iloc[start : start + BATCH_SIZE]
                            p = np.asarray(model.predict_proba(chunk)[:, 1], dtype=float)
                            if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
                                raise ValueError("Mô hình trả về xác suất không hợp lệ.")
                            all_probabilities.append(p)

                    probabilities = np.concatenate(all_probabilities)
                    scores = np.array(
                        [calculate_credit_score(p) for p in probabilities], dtype=int
                    )
                    groups = np.searchsorted(CUTOFFS, scores, side="left") + 1
                    risk_high = probabilities >= THRESHOLD

                    results = pd.DataFrame({
                        "SK_ID_CURR": ids.to_numpy(),
                        "PD": probabilities,
                        "PD_PERCENT": np.round(probabilities * 100, 4),
                        "CREDIT_SCORE": scores,
                        "SCORE_GROUP": groups,
                        "RISK_PREDICTION": risk_high.astype(int),
                        "RISK_LABEL": np.where(risk_high, "Rủi ro cao", "Rủi ro thấp"),
                    })

                    try:
                        saved_count = save_batch_predictions(
                            results, get_model_id(config["model_name"], THRESHOLD)
                        )
                        st.session_state["batch_save_status"] = (
                            f"Đã lưu {saved_count:,} dự báo vào PostgreSQL."
                        )
                    except Exception as db_exc:
                        st.session_state["batch_save_status"] = (
                            f"Dự báo thành công nhưng lưu lịch sử thất bại: {db_exc}"
                        )

                    st.session_state["batch_result"] = results
                    st.session_state["batch_file_name"] = uploaded.name

                except Exception as exc:
                    st.error(f"Dự báo hàng loạt thất bại: {exc}")

            if (
                st.session_state.get("batch_file_name") == uploaded.name
                and "batch_result" in st.session_state
            ):
                results = st.session_state["batch_result"]

                if st.session_state.get("batch_save_status"):
                    st.info(st.session_state["batch_save_status"])

                st.subheader("3. Kết quả dự báo")
                a, b, c = st.columns(3)
                a.metric("Số khách hàng", f"{len(results):,}")
                b.metric("Rủi ro cao", f"{int(results['RISK_PREDICTION'].sum()):,}")
                c.metric("Credit Score TB", f"{results['CREDIT_SCORE'].mean():.1f}")

                st.subheader("4. Phân bố dự báo")
                counts = (
                    results["RISK_LABEL"]
                    .value_counts()
                    .rename_axis("Phân loại")
                    .to_frame("Số khách hàng")
                )
                st.bar_chart(counts)

                group_counts = (
                    results["SCORE_GROUP"]
                    .value_counts()
                    .reindex(range(1, N_GROUPS + 1), fill_value=0)
                    .rename_axis("Nhóm điểm")
                    .to_frame("Số khách hàng")
                )
                st.markdown("**Phân bố theo nhóm Credit Score**")
                st.bar_chart(group_counts)

                st.dataframe(results, hide_index=True, use_container_width=True)

                csv_bytes = results.to_csv(index=False).encode("utf-8-sig")
                st.download_button(
                    "Tải kết quả CSV",
                    data=csv_bytes,
                    file_name="credit_risk_batch_results.csv",
                    mime="text/csv",
                    use_container_width=True,
                )


# ============================================================
# PAGE 4: LỊCH SỬ DỰ BÁO
# ============================================================
elif page == "Lịch sử dự báo":
    st.markdown('<div class="section-kicker">04  ·  LỊCH SỬ</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-header">', unsafe_allow_html=True)
    st.title("Lịch sử dự báo")
    st.markdown('</div>', unsafe_allow_html=True)

    limit = st.selectbox("Số bản ghi gần nhất", [100, 500, 1000, 5000], index=1)

    try:
        history = pd.DataFrame([dict(r) for r in get_prediction_history(limit=limit)])
    except Exception as exc:
        st.error(f"Không thể đọc lịch sử PostgreSQL: {exc}")
        st.stop()

    if history.empty:
        st.info("Chưa có lịch sử dự báo.")
    else:
        customer_query = st.text_input("Tìm theo mã khách hàng").strip()
        types = {"Đơn lẻ": "single", "Hàng loạt": "batch", "Kịch bản": "scenario"}
        selected_types = st.multiselect(
            "Loại dự báo", list(types), default=list(types)
        )

        filtered = history[
            history["prediction_type"].isin([types[t] for t in selected_types])
        ].copy()

        if customer_query:
            filtered = filtered[
                filtered["customer_id"]
                .fillna("")
                .astype(str)
                .str.contains(customer_query, case=False, regex=False)
            ]

        a, b, c = st.columns(3)
        a.metric("Bản ghi hiển thị", f"{len(filtered):,}")
        b.metric("TARGET = 1", f"{int(filtered['predicted_target'].sum()):,}")
        c.metric("Số khách hàng", f"{filtered['customer_id'].nunique():,}")

        st.dataframe(filtered, hide_index=True, use_container_width=True)

        st.download_button(
            "Xuất lịch sử CSV",
            data=filtered.to_csv(index=False).encode("utf-8-sig"),
            file_name="prediction_history.csv",
            mime="text/csv",
            use_container_width=True,
        )