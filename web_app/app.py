from pathlib import Path
import sys
import hashlib

import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Credit Risk",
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
TEST_DATA = DATA_DIR / "application_test_features.csv"

def load_styles():
    css_path = ROOT / "assets" / "styles.css"
    st.markdown(f"<style>{css_path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


load_styles()


def page_header(title, description):
    st.title(title)
    st.caption(description)


@st.cache_resource
def load_models():
    return (
        joblib.load(MODELS_DIR / "best_model.joblib"),
        joblib.load(MODELS_DIR / "model_config.joblib"),
    )


@st.cache_data
def load_data(path, file_mtime, features):
    df = pd.read_csv(path, low_memory=False)
    required = ["SK_ID_CURR", *features]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Thiếu cột: {missing}")
    if df.empty or df["SK_ID_CURR"].isna().any() or df["SK_ID_CURR"].duplicated().any():
        raise ValueError("Dữ liệu rỗng hoặc mã khách hàng thiếu/trùng")
    return df[required].copy()


def select_customer(prefix):
    if not TEST_DATA.exists():
        st.error("Chưa có dataset/processed/application_test_features.csv.")
        st.stop()
    with st.container(border=True):
        st.subheader("Thông tin hồ sơ khách hàng")
        with st.form(f"{prefix}_lookup", border=False):
            left, right = st.columns([4, 1], vertical_alignment="bottom")
            with left:
                entered = st.number_input("Mã khách hàng (SK_ID_CURR)", min_value=0, step=1,
                    value=st.session_state.get(f"{prefix}_selected"), placeholder="Ví dụ: 100005")
            with right:
                submitted = st.form_submit_button("Tra cứu", type="primary", use_container_width=True)
        if submitted:
            st.session_state[f"{prefix}_selected"] = entered
        customer_id = st.session_state.get(f"{prefix}_selected")
    if customer_id is None:
        st.info("Nhập mã khách hàng để bắt đầu.")
        st.stop()
    try:
        df = load_data(str(TEST_DATA), TEST_DATA.stat().st_mtime_ns, tuple(FEATURES))
    except Exception as exc:
        st.error(f"Không thể đọc dữ liệu khách hàng: {exc}")
        st.stop()
    customer = df.loc[df["SK_ID_CURR"] == customer_id].copy()
    if customer.empty:
        st.warning("Không tìm thấy mã khách hàng.")
        st.stop()
    return customer_id, customer


try:
    model, config = load_models()
    FEATURES = list(config["features"])
    CAT_FEATURES = list(config["cat_features"])
    THRESHOLD = float(config["threshold"])

    if not FEATURES or len(FEATURES) != len(set(FEATURES)):
        raise ValueError("Danh sách đặc trưng rỗng hoặc trùng")
    if not set(CAT_FEATURES).issubset(FEATURES):
        raise ValueError("Đặc trưng phân loại không nằm trong FEATURES")
    if not 0 < THRESHOLD < 1:
        raise ValueError("Ngưỡng phân loại không hợp lệ")

except Exception as exc:
    st.error(f"Không thể tải mô hình hoặc cấu hình: {exc}")
    st.stop()


def prepare_input(customer):
    x = customer[FEATURES].copy()
    missing = config.get("categorical_missing_value", "Missing")
    for col in CAT_FEATURES:
        x[col] = x[col].astype(object).fillna(missing).astype(str)
    return x


FEATURE_LABELS = {'AMT_INCOME_TOTAL': 'Thu nhập',
 'AMT_CREDIT': 'Số tiền vay',
 'AMT_ANNUITY': 'Khoản trả góp',
 'AMT_GOODS_PRICE': 'Giá trị hàng hóa',
 'CNT_CHILDREN': 'Số con',
 'CNT_FAM_MEMBERS': 'Số thành viên gia đình',
 'AGE_YEARS': 'Độ tuổi',
 'YEARS_EMPLOYED': 'Thời gian làm việc',
 'DAYS_EMPLOYED_ANOM': 'Dấu hiệu bất thường về thời gian làm việc',
 'DAYS_REGISTRATION': 'Thời gian đăng ký thông tin',
 'DAYS_ID_PUBLISH': 'Thời gian cấp giấy tờ tùy thân',
 'DAYS_LAST_PHONE_CHANGE': 'Thời gian thay đổi số điện thoại',
 'OWN_CAR_AGE': 'Tuổi xe sở hữu',
 'REGION_POPULATION_RELATIVE': 'Tỷ lệ dân số khu vực',
 'REGION_RATING_CLIENT_W_CITY': 'Xếp hạng khu vực cư trú',
 'OBS_30_CNT_SOCIAL_CIRCLE': 'Số người liên quan được theo dõi quá hạn 30 ngày',
 'DEF_30_CNT_SOCIAL_CIRCLE': 'Số người liên quan quá hạn 30 ngày',
 'AMT_REQ_CREDIT_BUREAU_YEAR': 'Số lượt truy vấn tín dụng trong năm',
 'EXT_SOURCE_1': 'Điểm đánh giá bên ngoài 1',
 'EXT_SOURCE_2': 'Điểm đánh giá bên ngoài 2',
 'EXT_SOURCE_3': 'Điểm đánh giá bên ngoài 3',
 'EXT_SOURCE_MEAN': 'Điểm đánh giá trung bình bên ngoài',
 'EXT_SOURCE_MIN': 'Điểm đánh giá bên ngoài thấp nhất',
 'ANNUITY_INCOME_RATIO': 'Tỷ lệ khoản trả góp trên thu nhập',
 'CREDIT_INCOME_RATIO': 'Tỷ lệ khoản vay trên thu nhập',
 'ANNUITY_CREDIT_RATIO': 'Tỷ lệ khoản trả góp trên khoản vay',
 'CREDIT_GOODS_RATIO': 'Tỷ lệ khoản vay trên giá trị hàng hóa',
 'INCOME_PER_PERSON': 'Thu nhập bình quân mỗi thành viên',
 'EMPLOYED_AGE_RATIO': 'Tỷ lệ thời gian làm việc trên độ tuổi',
 'BUREAU_CNT': 'Số khoản tín dụng tại tổ chức khác',
 'BUREAU_ACTIVE_CNT': 'Số khoản tín dụng đang hoạt động',
 'BUREAU_OVERDUE_DAYS_MAX': 'Số ngày quá hạn tối đa',
 'BUREAU_DAYS_CREDIT_MEAN': 'Thời điểm cấp tín dụng trung bình',
 'BUREAU_CREDIT_SUM': 'Tổng giá trị tín dụng',
 'BUREAU_DEBT_SUM': 'Tổng dư nợ tín dụng',
 'BUREAU_OVERDUE_SUM': 'Tổng số tiền quá hạn',
 'BUREAU_DEBT_CREDIT_RATIO': 'Tỷ lệ dư nợ trên tổng tín dụng',
 'BB_MONTH_COUNT': 'Số bản ghi lịch sử theo tháng',
 'BB_DPD_MONTHS': 'Số bản ghi tháng quá hạn',
 'BB_DPD_RATIO': 'Tỷ lệ bản ghi tháng quá hạn',
 'BB_MONTHS_BALANCE_MEAN': 'Thời điểm ghi nhận tín dụng trung bình',
 'PREV_CNT': 'Số đơn vay trước đây',
 'PREV_REFUSED_CNT': 'Số đơn vay từng bị từ chối',
 'PREV_AMT_CREDIT_MEAN': 'Giá trị khoản vay trước đây trung bình',
 'PREV_DAYS_DECISION_MEAN': 'Thời điểm quyết định khoản vay trung bình',
 'PREV_REFUSED_RATIO': 'Tỷ lệ đơn vay từng bị từ chối',
 'INST_PERIOD_COUNT': 'Số kỳ thanh toán được ghi nhận',
 'INST_DAYS_LATE_MEAN': 'Số ngày thanh toán trễ trung bình',
 'INST_DAYS_LATE_MAX': 'Số ngày thanh toán trễ tối đa',
 'INST_LATE_RATIO': 'Tỷ lệ thanh toán trễ hạn',
 'INST_PAYMENT_RATIO': 'Tỷ lệ thanh toán trả góp',
 'CC_RECORD_COUNT': 'Số bản ghi lịch sử thẻ tín dụng',
 'CC_UTILIZATION_MEAN': 'Tỷ lệ sử dụng hạn mức thẻ tín dụng',
 'CC_DPD_MAX': 'Số ngày quá hạn thẻ tín dụng tối đa',
 'POS_CNT': 'Số bản ghi lịch sử POS/Cash',
 'POS_DPD_MAX': 'Số ngày quá hạn POS/Cash tối đa',
 'POS_DPD_DEF_MAX': 'Số ngày quá hạn POS/Cash theo DPD_DEF tối đa',
 'POS_DPD_RATIO': 'Tỷ lệ bản ghi POS/Cash quá hạn',
 'POS_INSTALMENT_FUTURE_MEAN': 'Số kỳ trả góp còn lại trung bình',
 'POS_COMPLETED_CNT': 'Số bản ghi POS/Cash đã hoàn thành',
 'NAME_CONTRACT_TYPE': 'Loại hợp đồng',
 'CODE_GENDER': 'Giới tính',
 'FLAG_OWN_CAR': 'Tình trạng sở hữu xe',
 'FLAG_OWN_REALTY': 'Tình trạng sở hữu bất động sản',
 'NAME_INCOME_TYPE': 'Loại thu nhập',
 'NAME_EDUCATION_TYPE': 'Trình độ học vấn',
 'NAME_FAMILY_STATUS': 'Tình trạng hôn nhân',
 'NAME_HOUSING_TYPE': 'Loại hình nhà ở',
 'OCCUPATION_TYPE': 'Nghề nghiệp'}

TRANSLATIONS = {
    "M":"Nam", "F":"Nữ", "Y":"Có", "N":"Không",
    "Cash loans":"Vay tiền mặt", "Revolving loans":"Vay tuần hoàn",
    "Working":"Đang làm việc", "Pensioner":"Nghỉ hưu", "State servant":"Công chức",
    "Commercial associate":"Nhân viên kinh doanh", "Student":"Sinh viên", "Unemployed":"Thất nghiệp",
    "Businessman":"Doanh nhân", "Maternity leave":"Nghỉ thai sản",
    "Married":"Đã kết hôn", "Single / not married":"Độc thân", "Civil marriage":"Sống chung",
    "Separated":"Ly thân", "Widow":"Góa", "Higher education":"Đại học",
    "Secondary / secondary special":"Trung học / trung cấp", "Incomplete higher":"Đại học chưa hoàn thành",
    "Lower secondary":"Trung học cơ sở", "Academic degree":"Có học vị",
    "House / apartment":"Nhà riêng / Căn hộ", "Rented apartment":"Căn hộ thuê",
    "With parents":"Sống cùng cha mẹ", "Municipal apartment":"Nhà ở đô thị",
    "Office apartment":"Nhà ở cơ quan", "Co-op apartment":"Căn hộ hợp tác xã",
    "High skill tech staff":"Nhân viên kỹ thuật trình độ cao", "Laborers":"Lao động phổ thông",
    "Sales staff":"Nhân viên bán hàng", "Core staff":"Nhân viên chủ chốt", "Managers":"Quản lý",
    "Drivers":"Tài xế", "Accountants":"Kế toán", "Medicine staff":"Nhân viên y tế",
    "Security staff":"Bảo vệ", "Cooking staff":"Nhân viên bếp", "Cleaning staff":"Nhân viên vệ sinh",
    "Private service staff":"Nhân viên dịch vụ cá nhân", "Low-skill Laborers":"Lao động ít kỹ năng",
    "Waiters/barmen staff":"Nhân viên phục vụ", "Secretaries":"Thư ký", "Realty agents":"Môi giới bất động sản",
    "HR staff":"Nhân viên nhân sự", "IT staff":"Nhân viên CNTT",
}

def format_profile_value(c, v):
    if pd.isna(v) or str(v).strip() in ("", "Missing", "XNA", "Unknown"):
        return "Chưa có thông tin"
    if c in CAT_FEATURES:
        return TRANSLATIONS.get(str(v), str(v))
    v = float(v)
    if not np.isfinite(v):
        return "Chưa có thông tin"
    if c == "AGE_YEARS":
        return f"{int(v)} tuổi"
    if c == "YEARS_EMPLOYED":
        years, months = divmod(round(v * 12), 12)
        return f"{years} năm {months} tháng"
    if c == "DAYS_EMPLOYED_ANOM":
        return {0: "Không phát hiện", 1: "Có giá trị bất thường"}.get(v, str(v))
    if c == "OWN_CAR_AGE":
        return f"{v:g} năm"
    if c.endswith("_RATIO") or c in ("CC_UTILIZATION_MEAN", "REGION_POPULATION_RELATIVE"):
        return f"{v*100:.2f}%".replace(".", ",")
    if c.startswith("EXT_SOURCE_"):
        return f"{v:.4f}".replace(".", ",")
    return f"{v:,.2f}".rstrip("0").rstrip(".").translate(str.maketrans(",.", ".,"))


def safe_ratio(n, d):
    if pd.isna(n) or pd.isna(d) or not np.isfinite([n, d]).all() or d <= 0:
        return np.nan
    return n / d


def financial_features(row):
    pairs = {
        "ANNUITY_INCOME_RATIO": ("AMT_ANNUITY", "AMT_INCOME_TOTAL"),
        "CREDIT_INCOME_RATIO": ("AMT_CREDIT", "AMT_INCOME_TOTAL"),
        "ANNUITY_CREDIT_RATIO": ("AMT_ANNUITY", "AMT_CREDIT"),
        "CREDIT_GOODS_RATIO": ("AMT_CREDIT", "AMT_GOODS_PRICE"),
        "INCOME_PER_PERSON": ("AMT_INCOME_TOTAL", "CNT_FAM_MEMBERS"),
        "EMPLOYED_AGE_RATIO": ("YEARS_EMPLOYED", "AGE_YEARS"),
    }
    return {c: safe_ratio(row.get(n, np.nan), row.get(d, np.nan)) for c, (n, d) in pairs.items()}


def show_customer_profile(customer):
    row = customer.iloc[0]
    groups = {
        "Cá nhân và nghề nghiệp": ["AGE_YEARS", "CODE_GENDER", "NAME_EDUCATION_TYPE", "NAME_FAMILY_STATUS", "OCCUPATION_TYPE", "NAME_INCOME_TYPE", "YEARS_EMPLOYED", "CNT_CHILDREN", "CNT_FAM_MEMBERS", "NAME_HOUSING_TYPE", "FLAG_OWN_CAR", "FLAG_OWN_REALTY", "OWN_CAR_AGE", "EMPLOYED_AGE_RATIO", "DAYS_EMPLOYED_ANOM"],
        "Tài chính và khoản vay": ["NAME_CONTRACT_TYPE", "AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY", "AMT_GOODS_PRICE", "ANNUITY_INCOME_RATIO", "CREDIT_INCOME_RATIO", "ANNUITY_CREDIT_RATIO", "CREDIT_GOODS_RATIO", "INCOME_PER_PERSON"],
        "Lịch sử tín dụng": [c for c in FEATURES if c.startswith(("BUREAU_", "BB_", "PREV_", "AMT_REQ_"))],
        "Lịch sử thanh toán": [c for c in FEATURES if c.startswith(("INST_", "CC_", "POS_"))],
        "Đánh giá bên ngoài": [c for c in FEATURES if c.startswith("EXT_SOURCE_")],
    }
    used = {c for cols in groups.values() for c in cols}
    groups["Thông tin bổ sung"] = [c for c in FEATURES if c not in used]
    def display_value(c):
        return format_profile_value(c, row[c])
    st.caption("Các giá trị tài chính giữ nguyên đơn vị gốc của dataset, không quy đổi sang VND. Giá trị thiếu không đồng nghĩa với 0.")
    tabs = st.tabs(list(groups))
    for tab, (heading, cols) in zip(tabs, groups.items()):
        cols = [c for c in cols if c in FEATURES and c in row.index]
        with tab:
            st.dataframe(pd.DataFrame({
                "Thông tin": [FEATURE_LABELS.get(c, c) for c in cols],
                "Giá trị": [display_value(c) for c in cols],
            }), hide_index=True, use_container_width=True, height=min(520, 38 + 35 * len(cols)))


def show_shap_explanation(x, probability):
    import re
    import xgboost as xgb
    from scipy.special import expit
    import plotly.graph_objects as go

    st.subheader("3. Giải thích dự báo bằng SHAP")
    try:
        preprocessor = model.named_steps["preprocess"]
        encoder = model.named_steps["encode"]
        estimator = model.named_steps["model"]
        encoded = encoder.transform(preprocessor.transform(x))
        originals = [n.split("__", 1)[-1] for n in preprocessor.get_feature_names_out()]
        names = encoder.get_feature_names_out()
        mapping = []
        for name in names:
            match = re.fullmatch(r"(?:num|cat)__x(\d+)(?:_.*)?", name)
            if match is None:
                raise ValueError(f"Không thể ánh xạ {name}")
            mapping.append(originals[int(match.group(1))])
        if len(names) != encoded.shape[1] or set(mapping) != set(FEATURES):
            raise ValueError("Ánh xạ đặc trưng không khớp mô hình")
        booster = estimator.get_booster()
        best = getattr(estimator, "best_iteration", None)
        dm = xgb.DMatrix(encoded, missing=estimator.missing,
                         feature_names=booster.feature_names, feature_types=booster.feature_types)
        contributions = booster.predict(dm, pred_contribs=True, approx_contribs=False,
                                        iteration_range=(0, best + 1) if best is not None else (0, 0))[0]
        grouped = dict.fromkeys(FEATURES, 0.0)
        for name, value in zip(mapping, contributions[:-1]):
            grouped[name] += float(value)
        base = float(contributions[-1])
        if not np.isclose(expit(base + sum(grouped.values())), probability, atol=1e-5, rtol=0):
            raise ValueError("SHAP không tái tạo được xác suất dự báo")
        result = pd.DataFrame({"FEATURE": list(grouped), "SHAP": list(grouped.values())})
        result["ABS"] = result.SHAP.abs()
        result["LABEL"] = result.FEATURE.map(lambda c: FEATURE_LABELS.get(c, c))
        result["VALUE"] = result.FEATURE.map(lambda c: format_profile_value(c, x.iloc[0][c]))
        top = result.nlargest(12, "ABS").iloc[::-1]
        labels = [f"{label}<br>Giá trị: {value}" for label, value in zip(top.LABEL, top.VALUE)]
        texts = [f"{v:+.4f}" if v != 0 else "0.0000" for v in top.SHAP]
        fig = go.Figure(go.Bar(
            x=top.SHAP, y=labels, orientation="h",
            marker_color=["#b91c1c" if v > 0 else "#15803d" if v < 0 else "#94a3b8" for v in top.SHAP],
            text=texts, texttemplate="%{text}", textposition="outside", cliponaxis=False, width=0.52,
            textfont=dict(size=12, color="#172b4d"),
            hovertemplate="%{y}<br>%{text}<extra></extra>"))
        span = max(float(top.ABS.max()), 0.001)
        fig.update_layout(template="plotly_white", paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
                          height=650, bargap=0.48, margin=dict(l=40,r=85,t=35,b=75), xaxis_title="Đóng góp SHAP (log-odds)",
                          xaxis=dict(range=[min(0, float(top.SHAP.min())) - span * 0.25,
                                            max(0, float(top.SHAP.max())) + span * 0.25],
                                     zeroline=True, zerolinecolor="#94a3b8", gridcolor="#dce5ef"),
                          yaxis=dict(automargin=True, ticklabelstandoff=24, tickfont=dict(size=13)), font=dict(color="#172b4d"))
        st.markdown("**SHAP Local – 12 đặc trưng đóng góp lớn nhất**")
        st.caption("Thanh đỏ: đóng góp dương (+) · Thanh xanh: đóng góp âm (−)")
        st.plotly_chart(fig, use_container_width=True, theme=None)
        st.caption("Đỏ: tăng rủi ro dự báo; xanh: giảm rủi ro dự báo so với giá trị cơ sở. SHAP không phải mức thay đổi phần trăm xác suất.")
        st.write(f"Xác suất cơ sở: {expit(base):.2%}. Xác suất hồ sơ: {probability:.2%}. Ngưỡng phân loại: {THRESHOLD:.0%}.")
        st.caption("Đóng góp phản ánh hành vi mô hình, không chứng minh quan hệ nhân quả. Giá trị thiếu có thể được pipeline điền khuyết; giới tính và các biến nhạy cảm không nên dùng làm căn cứ quyết định cấp tín dụng.")
        with st.expander("Bảng đóng góp của toàn bộ đặc trưng"):
            st.dataframe(result.sort_values("ABS", ascending=False)[["LABEL","VALUE","SHAP"]].rename(columns={"LABEL":"Đặc trưng","VALUE":"Giá trị đầu vào"}), hide_index=True, use_container_width=True)
    except Exception as exc:
        st.warning(f"Không thể giải thích SHAP Local: {exc}")

    st.markdown("**SHAP Global – mức đóng góp trên tập Test**")
    try:
        path = ROOT / "results" / "model_explanation" / "shap_global_importance.csv"
        if not path.exists():
            st.info("Chưa có file shap_global_importance.csv từ notebook giải thích mô hình.")
            return
        data = pd.read_csv(path)
        if set(data.FEATURE) != set(FEATURES) or data.FEATURE.duplicated().any():
            raise ValueError("Danh sách đặc trưng Global không khớp")
        data["MEAN_ABS_SHAP"] = pd.to_numeric(data["MEAN_ABS_SHAP"], errors="raise")
        if not np.isfinite(data.MEAN_ABS_SHAP).all() or (data.MEAN_ABS_SHAP < 0).any():
            raise ValueError("Giá trị Global không hợp lệ")
        top = data.nlargest(15,"MEAN_ABS_SHAP").iloc[::-1]
        fig = go.Figure(go.Bar(x=top.MEAN_ABS_SHAP, y=top.FEATURE.map(lambda c: FEATURE_LABELS.get(c,c)), orientation="h", marker_color="#2563eb", width=0.52, text=[f"{v:.4f}" for v in top.MEAN_ABS_SHAP], textposition="outside", cliponaxis=False, textfont=dict(color="#172b4d", size=12)))
        fig.update_layout(template="plotly_white", paper_bgcolor="#ffffff", plot_bgcolor="#ffffff", height=650,
                          bargap=0.48, margin=dict(l=40,r=85,t=35,b=75), xaxis=dict(range=[0, max(float(top.MEAN_ABS_SHAP.max())*1.25, 0.001)], gridcolor="#dce5ef"), yaxis=dict(automargin=True, ticklabelstandoff=24, tickfont=dict(size=13)), xaxis_title="Trung bình |SHAP|", font=dict(color="#172b4d"))
        st.plotly_chart(fig, use_container_width=True, theme=None)
        st.caption("Kết quả lưu từ notebook trên tập Test, không phải riêng hồ sơ hiện tại. File phải được tạo từ đúng phiên bản mô hình đang sử dụng.")
    except Exception as exc:
        st.warning(f"Không thể hiển thị SHAP Global: {exc}")


def result_card(column, label, value, color):
    column.markdown(f'<div class="result-card"><div class="result-label">{label}</div><div class="result-value" style="color:{color}">{value}</div></div>', unsafe_allow_html=True)


def show_probability_chart(probability):
    st.markdown("**Xác suất dự báo so với ngưỡng**")
    color = "#b91c1c" if probability >= THRESHOLD else "#2563eb"
    st.markdown(f'<div class="risk-track"><div class="risk-fill" style="width:{probability*100:.4f}%;background:{color}"></div><div class="risk-marker" style="left:{THRESHOLD*100:.4f}%"></div></div>', unsafe_allow_html=True)
    st.markdown(f'<div style="position:relative;height:28px;font-size:.82rem;color:#526674"><span style="position:absolute;left:0">0%</span><span style="position:absolute;left:{THRESHOLD*100:.4f}%;transform:translateX(-50%);color:#b91c1c">{THRESHOLD:.0%}</span><span style="position:absolute;right:0">100%</span></div>', unsafe_allow_html=True)
    st.caption(f"Xác suất: {probability:.2%} · Vạch đỏ: ngưỡng phân loại")


# SIDEBAR
with st.sidebar:
    st.markdown(
        '<div class="brand"><div class="brand-icon"><svg width="30" height="30" viewBox="0 0 32 32" fill="none" stroke="white" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 12L16 3l13 9M5 14h22M8 16v10M16 16v10M24 16v10M4 29h24"/></svg></div><div><div class="sidebar-brand">Credit Risk</div><div class="sidebar-sub">Prediction System</div></div></div>',
        unsafe_allow_html=True,
    )
    st.caption("CHỨC NĂNG")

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


# DỰ BÁO KHÁCH HÀNG
if page == "Dự báo khách hàng":
    page_header("Dự báo rủi ro tín dụng", "Tra cứu hồ sơ, dự báo khả năng gặp khó khăn thanh toán và giải thích kết quả.")

    customer_id, customer = select_customer("single")
    st.success(f"Hồ sơ #{customer_id}")
    overview = st.columns(3)
    for col, feature in zip(overview, ["AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY"]):
        col.metric(FEATURE_LABELS[feature], format_profile_value(feature, customer.iloc[0][feature]))
    with st.expander("Chi tiết hồ sơ khách hàng", expanded=False):
        show_customer_profile(customer)


    if st.button("Phân tích khách hàng", type="primary", use_container_width=True):
        st.session_state.pop("single_result", None)
        try:
            x = prepare_input(customer)
            probability = float(model.predict_proba(x)[0, 1])
            if not np.isfinite(probability) or not 0 <= probability <= 1:
                raise ValueError("Xác suất không hợp lệ")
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
                )
                st.success(f"Đã lưu lịch sử #{record_id}")
            except Exception as db_exc:
                st.warning(f"Dự báo thành công nhưng chưa lưu được lịch sử: {db_exc}")

            st.session_state["single_result"] = (customer_id, TEST_DATA.stat().st_mtime_ns, probability)
    saved = st.session_state.get("single_result")
    if saved and saved[:2] == (customer_id, TEST_DATA.stat().st_mtime_ns):
        probability = saved[2]
        prediction = int(probability >= THRESHOLD)
        x = prepare_input(customer)
        st.divider()
        st.subheader("Kết quả đánh giá")

        a, b, c = st.columns(3)
        result_card(a, "Xác suất rủi ro", f"{probability:.2%}", "#2563eb")
        result_card(b, "Phân loại", "Rủi ro cao" if prediction else "Rủi ro thấp", "#b91c1c" if prediction else "#15803d")
        result_card(c, "Ngưỡng phân loại", f"{THRESHOLD:.2%}", "#0f172a")

        if prediction:
            st.warning(f"Xác suất {probability:.2%} ≥ ngưỡng {THRESHOLD:.0%}")
        else:
            st.success(f"Xác suất {probability:.2%} < ngưỡng {THRESHOLD:.0%}")

        with st.container(border=True):
            show_probability_chart(probability)
        show_shap_explanation(x, probability)

        with st.expander(f"Xem {len(FEATURES)} đặc trưng đầu vào"):
            st.dataframe(
                x.T.rename(columns={x.index[0]: "Giá trị"}),
                use_container_width=True,
            )


# MÔ PHỎNG KỊCH BẢN
elif page == "Mô phỏng kịch bản":
    page_header("Phân tích kịch bản", "Điều chỉnh thông tin tài chính và so sánh xác suất trước – sau.")

    st.caption("Các giá trị tài chính giữ nguyên đơn vị gốc của dữ liệu. Mô phỏng không chứng minh quan hệ nhân quả.")

    customer_id, customer = select_customer("scenario")

    editable = ["AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY"]
    labels = {
        "AMT_INCOME_TOTAL": "Thu nhập",
        "AMT_CREDIT": "Số tiền vay",
        "AMT_ANNUITY": "Khoản trả góp",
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
        ratios = financial_features(x.iloc[0])
        for c in ("ANNUITY_INCOME_RATIO", "CREDIT_INCOME_RATIO", "ANNUITY_CREDIT_RATIO", "INCOME_PER_PERSON", "CREDIT_GOODS_RATIO"):
            if c in FEATURES:
                x[c] = ratios[c]
        return x

    controls, comparison = st.columns([1, 2], gap="medium")
    with controls:
        st.subheader("Điều chỉnh thông tin tài chính")
        ranges = {c: (max(0.01, v * 0.5), v * 1.5) for c, v in initial.items()}
        values = {}
        for c in editable:
            lo, hi = ranges[c]
            if hi <= lo:
                hi = lo + 1.0
            values[c] = st.slider(
                labels[c],
                min_value=float(lo),
                max_value=float(hi),
                value=float(initial[c]),
                key=f"sensitivity_{customer_id}_{c}",
                format="%.2f",
            )

    try:
        x_original = prepare_input(customer)
        x_selected = make_scenario(values)
        p_before, p_after = model.predict_proba(
            pd.concat([x_original, x_selected], ignore_index=True)
        )[:, 1]
        p_before, p_after = float(p_before), float(p_after)
        if not np.isfinite([p_before, p_after]).all() or not all(0 <= p <= 1 for p in (p_before, p_after)):
            raise ValueError("Xác suất không hợp lệ.")
    except Exception as exc:
        st.error(f"Không thể mô phỏng: {exc}")
        st.stop()

    with comparison:
        st.subheader("Kết quả cập nhật")
        a, b, c = st.columns(3)
        a.metric(
            "Xác suất rủi ro",
            f"{p_after:.2%}",
            f"{(p_after - p_before) * 100:+.2f} điểm %",
            delta_color="inverse",
        )
        b.metric("Xác suất ban đầu", f"{p_before:.2%}")

        c.metric("Phân loại", "Rủi ro cao" if p_after >= THRESHOLD else "Rủi ro thấp")

        import plotly.graph_objects as go

        fig_compare = go.Figure()
        fig_compare.add_trace(
            go.Bar(
                x=["Ban đầu", "Đang chọn"],
                y=[p_before * 100, p_after * 100],
                marker_color=["#64748b", "#15803d"],
                name="Xác suất",
                text=[f"{p_before*100:.2f}%", f"{p_after*100:.2f}%"],
                textposition="outside",
                textfont=dict(size=13, color="#172b4d"),
            )
        )
        fig_compare.add_hline(
            y=THRESHOLD * 100,
            line_dash="dash",
            line_color="#a16207",
            line_width=2,
            annotation_text=f"Ngưỡng {THRESHOLD:.0%}",
            annotation_font_color="#a16207",
        )
        fig_compare.update_layout(
            title=dict(text="So sánh xác suất rủi ro", font=dict(size=16, color="#172b4d")),
            yaxis_title="Xác suất (%)",
            showlegend=False,
            height=390,
            margin=dict(l=40, r=30, t=60, b=40),
            template="plotly_white",
            paper_bgcolor="#ffffff",
            plot_bgcolor="#ffffff",
            font=dict(family="Inter, Segoe UI, Arial", color="#334155", size=13),
            bargap=0.4,
        )
        fig_compare.update_yaxes(
            gridcolor="#dce5ef",
            zeroline=False,
            tickfont=dict(color="#475569"),
            title_font=dict(color="#475569"),
        )
        fig_compare.update_xaxes(
            tickfont=dict(color="#475569", size=13),
        )
        st.plotly_chart(fig_compare, use_container_width=True, theme=None)

    st.subheader("Phân tích độ nhạy")
    st.caption("Mỗi biểu đồ chỉ điều chỉnh một yếu tố; hai yếu tố tài chính còn lại giữ nguyên theo hồ sơ gốc. Các tỷ lệ liên quan được tính lại. Kết quả không thể hiện quan hệ nhân quả.")

    def format_amount(value):
        return f"{value:,.2f}".translate(str.maketrans(",.", ".,")).removesuffix(",00")

    def sensitivity_chart(feature):
        original = initial[feature]
        selected = values[feature]
        lo, hi = ranges[feature]
        grid = np.unique(np.r_[np.linspace(lo, hi, 31), original, selected])
        rows = []
        for point in grid:
            candidate = dict(initial)
            candidate[feature] = float(point)
            rows.append(x_original.copy() if point == original else make_scenario(candidate))
        probabilities = np.asarray(model.predict_proba(pd.concat(rows, ignore_index=True))[:, 1], dtype=float)
        if not np.isfinite(probabilities).all() or np.any((probabilities < 0) | (probabilities > 1)):
            raise ValueError("Xác suất dự báo không hợp lệ.")
        before = float(probabilities[np.flatnonzero(grid == original)[0]])
        after = float(probabilities[np.flatnonzero(grid == selected)[0]])
        delta = (after - before) * 100
        with st.container(border=True):
            a, b, c = st.columns(3)
            a.metric("Giá trị ban đầu", format_amount(original))
            a.caption(f"Rủi ro: {before:.2%}")
            b.metric("Sau điều chỉnh", format_amount(selected))
            b.caption(f"Rủi ro: {after:.2%}")
            c.metric("Chênh lệch rủi ro", f"{delta:+.2f} điểm %")
            risk = lambda p: "Cao" if p >= THRESHOLD else "Thấp"
            c.caption(f"Phân loại: {risk(before)} → {risk(after)}")
            fig = go.Figure()
            upper = min(100, max(float(probabilities.max()) * 100, THRESHOLD * 100) * 1.18 + 1)
            fig.add_hrect(y0=0, y1=THRESHOLD*100, fillcolor="#15803d", opacity=0.055, line_width=0, layer="below")
            fig.add_hrect(y0=THRESHOLD*100, y1=upper, fillcolor="#b91c1c", opacity=0.055, line_width=0, layer="below")
            fig.add_trace(go.Scatter(x=grid, y=probabilities*100, mode="lines+markers", name="Đường độ nhạy", line=dict(color="#52728e", width=2.5), marker=dict(size=4), hovertemplate="Giá trị: %{x:,.2f}<br>Rủi ro: %{y:.2f}%<extra></extra>"))
            fig.add_hline(y=THRESHOLD*100, line_dash="dash", line_color="#a16207", annotation_text=f"Ngưỡng {THRESHOLD:.0%}", annotation_position="top right", annotation_font_color="#a16207")
            markers = [(original, before, "Ban đầu", "#2563eb", "circle", "bottom center"), (selected, after, "Sau điều chỉnh", "#b91c1c" if after >= THRESHOLD else "#15803d", "diamond", "top center")]
            if original == selected:
                markers = [(original, before, "Ban đầu = Sau điều chỉnh", "#2563eb", "diamond", "top center")]
            for point, probability, name, color, symbol, position in markers:
                fig.add_vline(x=point, line_dash="dot", line_color=color, opacity=0.65)
                fig.add_trace(go.Scatter(x=[point], y=[probability*100], mode="markers+text", name=name, text=[f"{probability:.2%}"], textposition=position, textfont=dict(color=color, size=13), marker=dict(color=color, symbol=symbol, size=12, line=dict(color="#ffffff", width=2)), hovertemplate="Giá trị: %{x:,.2f}<br>Rủi ro: %{y:.2f}%<extra>%{fullData.name}</extra>"))
            fig.update_layout(template="plotly_white", height=390, margin=dict(l=55,r=30,t=25,b=85), paper_bgcolor="#ffffff", plot_bgcolor="#ffffff", font=dict(family="Inter, Segoe UI, Arial", color="#334155", size=13), separators=",.", legend=dict(orientation="h", y=-0.25), hovermode="closest")
            fig.update_xaxes(title=f"{labels[feature]} (đơn vị gốc)", range=[lo-(hi-lo)*0.025, hi+(hi-lo)*0.025], tickformat=",.0f", separatethousands=True, gridcolor="#e0e7ef")
            fig.update_yaxes(title="Xác suất rủi ro (%)", range=[0, upper], ticksuffix="%", gridcolor="#dce5ef", zeroline=False)
            st.plotly_chart(fig, use_container_width=True, theme=None, key=f"chart_{feature}")

    tabs = st.tabs(["Thu nhập", "Số tiền vay", "Khoản trả góp"])
    for tab, feature in zip(tabs, editable):
        with tab:
            try:
                sensitivity_chart(feature)
            except Exception as exc:
                st.error(f"Không thể phân tích độ nhạy: {exc}")
    st.caption("Kết quả từng tab là mô phỏng riêng lẻ, không nhất thiết bằng kết quả kịch bản tổng thể phía trên.")

    st.subheader("So sánh thông tin tài chính")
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
            )
            st.success(f"Đã lưu kịch bản #{record_id}")
        except Exception as db_exc:
            st.error(f"Không lưu được kịch bản: {db_exc}")


# DỰ BÁO HÀNG LOẠT
elif page == "Dự báo hàng loạt":
    page_header("Dự báo hàng loạt", "Tải CSV đã xử lý, dự báo nhiều hồ sơ và xuất kết quả.")

    MAX_ROWS = 10000
    BATCH_SIZE = 1000
    REQUIRED = list(FEATURES)

    with st.container(border=True):
        st.subheader("Tải dữ liệu khách hàng")
        st.caption("CSV đã xử lý · Tối đa 10.000 khách hàng mỗi lần")
        uploaded = st.file_uploader("Chọn file CSV", type=["csv"], key="batch_csv")
        st.caption(f"File phải chứa đầy đủ {len(REQUIRED)} đặc trưng đầu vào. Mã khách hàng là tùy chọn.")
    if uploaded is None:
        with st.container(border=True):
            st.subheader("Kết quả dự báo")
            st.caption("Chưa có kết quả. Tải file CSV hợp lệ và chạy dự báo để xem phân bố rủi ro và bảng kết quả.")

    if uploaded is not None:
        try:
            upload_hash = hashlib.sha256(uploaded.getvalue()).hexdigest()
            if st.session_state.get("batch_file_hash") != upload_hash:
                st.session_state.pop("batch_result", None)
                st.session_state.pop("batch_file_name", None)
                st.session_state.pop("batch_save_status", None)
                st.session_state["batch_file_hash"] = upload_hash

            batch_key = upload_hash
            uploaded.seek(0)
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
                "Chạy dự báo", type="primary", use_container_width=True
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
                    risk_high = probabilities >= THRESHOLD

                    results = pd.DataFrame({
                        "SK_ID_CURR": ids.to_numpy(),
                        "PD": probabilities,
                        "PD_PERCENT": np.round(probabilities * 100, 4),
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
                    st.session_state["batch_file_key"] = batch_key

                except Exception as exc:
                    st.error(f"Dự báo hàng loạt thất bại: {exc}")

            if (
                st.session_state.get("batch_file_key") == batch_key
                and "batch_result" in st.session_state
            ):
                results = st.session_state["batch_result"]

                if st.session_state.get("batch_save_status"):
                    st.info(st.session_state["batch_save_status"])

                st.subheader("Kết quả dự báo")
                a, b, c = st.columns(3)
                a.metric("Số khách hàng", f"{len(results):,}")
                b.metric("Rủi ro cao", f"{int(results['RISK_PREDICTION'].sum()):,}")
                c.metric("Rủi ro thấp", f"{int((results['RISK_PREDICTION'] == 0).sum()):,}")

                st.subheader("Phân bố dự báo")
                import plotly.graph_objects as go
                labels = ["Rủi ro thấp", "Rủi ro cao"]
                totals = [int((results.RISK_PREDICTION == 0).sum()), int(results.RISK_PREDICTION.sum())]
                left, right = st.columns(2)
                fig = go.Figure(go.Pie(labels=labels, values=totals, hole=.65, sort=False,
                    marker=dict(colors=["#15803d", "#b91c1c"]), textinfo="percent", textposition="inside"))
                fig.add_annotation(text=f"{len(results):,}<br>Hồ sơ", x=.5, y=.5, showarrow=False, font=dict(size=16))
                fig.update_layout(template="plotly_white", paper_bgcolor="#ffffff", height=340,
                    margin=dict(l=20,r=20,t=20,b=20), legend=dict(orientation="h", y=-.08))
                left.plotly_chart(fig, use_container_width=True, theme=None)
                histogram = go.Figure(go.Histogram(x=results.PD_PERCENT, xbins=dict(start=0,end=100,size=5), marker_color="#2563eb"))
                histogram.add_vline(x=THRESHOLD*100, line_dash="dash", line_color="#94631c", annotation_text=f"Ngưỡng {THRESHOLD:.0%}")
                histogram.update_layout(template="plotly_white", paper_bgcolor="#ffffff", plot_bgcolor="#ffffff", height=340,
                    margin=dict(l=40,r=20,t=20,b=40), xaxis_title="Xác suất (%)", yaxis_title="Số khách hàng", xaxis=dict(range=[0,100]))
                right.plotly_chart(histogram, use_container_width=True, theme=None)


                st.dataframe(results.rename(columns={
                    "SK_ID_CURR": "Mã khách hàng", "PD": "Xác suất (0–1)",
                    "PD_PERCENT": "Xác suất (%)",
                    "RISK_PREDICTION": "Nhãn dự báo", "RISK_LABEL": "Phân loại"
                }), hide_index=True, use_container_width=True)

                csv_bytes = results.to_csv(index=False).encode("utf-8-sig")
                st.download_button(
                    "Tải kết quả CSV",
                    data=csv_bytes,
                    file_name="credit_risk_batch_results.csv",
                    mime="text/csv",
                    use_container_width=True,
                )


# LỊCH SỬ DỰ BÁO
elif page == "Lịch sử dự báo":
    page_header("Lịch sử dự báo", "Tra cứu và xuất các kết quả đã lưu trong PostgreSQL.")

    with st.container(border=True):
        f1, f2, f3 = st.columns([1, 2, 2])
        limit = f1.selectbox("Số bản ghi gần nhất", [100, 500, 1000, 5000], index=1)
        customer_query = f2.text_input("Tìm theo mã khách hàng").strip()
        types = {"Đơn lẻ": "single", "Hàng loạt": "batch", "Kịch bản": "scenario"}
        selected_types = f3.multiselect("Loại dự báo", list(types), default=list(types))

    try:
        history = pd.DataFrame([dict(r) for r in get_prediction_history(limit=limit)])
    except Exception as exc:
        st.error(f"Không thể đọc lịch sử PostgreSQL: {exc}")
        st.stop()

    if history.empty:
        st.info("Chưa có lịch sử dự báo.")
    else:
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
        b.metric("Dự báo rủi ro cao", f"{int(filtered['predicted_target'].sum()):,}")
        c.metric("Số khách hàng", f"{filtered['customer_id'].nunique():,}")


        display_history = filtered.copy()
        display_history["predicted_target"] = display_history["predicted_target"].map({0: "Rủi ro thấp", 1: "Rủi ro cao"})
        display_history["prediction_type"] = display_history["prediction_type"].map({v:k for k,v in types.items()}).fillna(display_history["prediction_type"])
        display_history["risk_probability"] = display_history["risk_probability"].map(lambda v: f"{float(v):.2%}")
        display_history["created_at"] = pd.to_datetime(display_history["created_at"], utc=True, errors="coerce").dt.tz_convert("Asia/Ho_Chi_Minh").dt.strftime("%d/%m/%Y %H:%M:%S")
        st.caption("Thời gian hiển thị theo giờ Việt Nam (UTC+7).")
        st.dataframe(display_history.rename(columns={
            "id":"Mã dự báo", "customer_id":"Mã khách hàng", "prediction_type":"Loại dự báo",
            "risk_probability":"Xác suất rủi ro", "predicted_target":"Phân loại",
            "model_name":"Mô hình",
            "version":"Phiên bản", "created_at":"Thời gian"
        }), hide_index=True, use_container_width=True)

        st.download_button(
            "Xuất lịch sử CSV",
            data=filtered.to_csv(index=False).encode("utf-8-sig"),
            file_name="prediction_history.csv",
            mime="text/csv",
            use_container_width=True,
        )