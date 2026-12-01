
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
DEMO_DIR = ROOT / "dataset" / "demo"

DEMO_DIR.mkdir(parents=True, exist_ok=True)

config = joblib.load(MODELS_DIR / "model_config.joblib")
model = joblib.load(MODELS_DIR / "best_model.joblib")

FEATURES = list(config["features"])
CAT_FEATURES = list(config["cat_features"])

N = 100
rng = np.random.default_rng(42)

# Khởi tạo các đặc trưng
df = pd.DataFrame(np.nan, index=range(N), columns=FEATURES)

# Mã khách hàng giả lập
df["SK_ID_CURR"] = np.arange(900001, 900001 + N)

# Thông tin tài chính
df["AMT_INCOME_TOTAL"] = rng.integers(80000, 350001, N)
df["AMT_CREDIT"] = rng.integers(100000, 1000001, N)
df["AMT_ANNUITY"] = (
    df["AMT_CREDIT"] * rng.uniform(0.03, 0.08, N)
).round(2)
df["AMT_GOODS_PRICE"] = (
    df["AMT_CREDIT"] * rng.uniform(0.8, 1.0, N)
).round(2)

# Thông tin cá nhân
df["CNT_CHILDREN"] = rng.integers(0, 4, N)
df["CNT_FAM_MEMBERS"] = (
    df["CNT_CHILDREN"] + rng.integers(1, 3, N)
)

df["AGE_YEARS"] = rng.integers(23, 66, N)
df["YEARS_EMPLOYED"] = (
    (df["AGE_YEARS"] - 18) * rng.uniform(0.1, 0.9, N)
).round(2)

df["DAYS_EMPLOYED_ANOM"] = 0
df["DAYS_REGISTRATION"] = -rng.integers(100, 15000, N)
df["DAYS_ID_PUBLISH"] = -rng.integers(100, 6000, N)
df["DAYS_LAST_PHONE_CHANGE"] = -rng.integers(0, 3000, N)

df["REGION_POPULATION_RELATIVE"] = rng.uniform(0.001, 0.07, N)
df["REGION_RATING_CLIENT_W_CITY"] = rng.integers(1, 4, N)

# Điểm tín dụng từ nguồn bên ngoài - giả lập
for col in ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]:
    df[col] = rng.uniform(0.1, 0.9, N)

# Tạo đặc trưng tài chính
df["ANNUITY_INCOME_RATIO"] = (
    df["AMT_ANNUITY"] / df["AMT_INCOME_TOTAL"]
)

df["CREDIT_INCOME_RATIO"] = (
    df["AMT_CREDIT"] / df["AMT_INCOME_TOTAL"]
)

df["ANNUITY_CREDIT_RATIO"] = (
    df["AMT_ANNUITY"] / df["AMT_CREDIT"]
)

df["CREDIT_GOODS_RATIO"] = (
    df["AMT_CREDIT"] / df["AMT_GOODS_PRICE"]
)

df["INCOME_PER_PERSON"] = (
    df["AMT_INCOME_TOTAL"] / df["CNT_FAM_MEMBERS"]
)

df["EMPLOYED_AGE_RATIO"] = (
    df["YEARS_EMPLOYED"] / df["AGE_YEARS"]
)

ext_cols = ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]

df["EXT_SOURCE_MEAN"] = df[ext_cols].mean(axis=1)
df["EXT_SOURCE_MIN"] = df[ext_cols].min(axis=1)

# Đặc trưng phân loại
categories = {
    "NAME_CONTRACT_TYPE": ["Cash loans", "Revolving loans"],
    "CODE_GENDER": ["M", "F"],
    "FLAG_OWN_CAR": ["Y", "N"],
    "FLAG_OWN_REALTY": ["Y", "N"],
    "NAME_INCOME_TYPE": [
        "Working", "Commercial associate", "State servant"
    ],
    "NAME_EDUCATION_TYPE": [
        "Secondary / secondary special",
        "Higher education"
    ],
    "NAME_FAMILY_STATUS": [
        "Married", "Single / not married"
    ],
    "NAME_HOUSING_TYPE": [
        "House / apartment", "With parents", "Rented apartment"
    ],
    "OCCUPATION_TYPE": [
        "Laborers", "Sales staff", "Managers", "Core staff"
    ],
}

for col, values in categories.items():
    df[col] = rng.choice(values, N)

df["OWN_CAR_AGE"] = np.where(
    df["FLAG_OWN_CAR"] == "Y",
    rng.integers(0, 21, N),
    np.nan,
)


# Bổ sung 30 hồ sơ giả lập có dấu hiệu rủi ro
risk_idx = df.index[-30:]

df.loc[risk_idx, "EXT_SOURCE_1"] = rng.uniform(0.01, 0.15, 30)
df.loc[risk_idx, "EXT_SOURCE_2"] = rng.uniform(0.01, 0.15, 30)
df.loc[risk_idx, "EXT_SOURCE_3"] = rng.uniform(0.01, 0.15, 30)

df.loc[risk_idx, "BUREAU_CNT"] = 8
df.loc[risk_idx, "BUREAU_ACTIVE_CNT"] = 5
df.loc[risk_idx, "BUREAU_OVERDUE_DAYS_MAX"] = 60
df.loc[risk_idx, "BUREAU_CREDIT_SUM"] = 500000
df.loc[risk_idx, "BUREAU_DEBT_SUM"] = 400000
df.loc[risk_idx, "BUREAU_OVERDUE_SUM"] = 30000
df.loc[risk_idx, "BUREAU_DEBT_CREDIT_RATIO"] = 0.8

df.loc[risk_idx, "PREV_CNT"] = 5
df.loc[risk_idx, "PREV_REFUSED_CNT"] = 3
df.loc[risk_idx, "PREV_REFUSED_RATIO"] = 0.6

df.loc[risk_idx, "INST_PERIOD_COUNT"] = 20
df.loc[risk_idx, "INST_DAYS_LATE_MEAN"] = 15
df.loc[risk_idx, "INST_DAYS_LATE_MAX"] = 60
df.loc[risk_idx, "INST_LATE_RATIO"] = 0.6
df.loc[risk_idx, "INST_PAYMENT_RATIO"] = 0.7

df.loc[risk_idx, "CC_RECORD_COUNT"] = 12
df.loc[risk_idx, "CC_UTILIZATION_MEAN"] = 0.95
df.loc[risk_idx, "CC_DPD_MAX"] = 60

# Tính lại đặc trưng tổng hợp
df["EXT_SOURCE_MEAN"] = df[ext_cols].mean(axis=1)
df["EXT_SOURCE_MIN"] = df[ext_cols].min(axis=1)

df = df[["SK_ID_CURR", *FEATURES]]

x = df[FEATURES].copy()

missing_label = config.get(
    "categorical_missing_value", "Missing"
)

for col in CAT_FEATURES:
    x[col] = x[col].fillna(missing_label).astype(str)

probabilities = model.predict_proba(x)[:, 1]

assert np.isfinite(probabilities).all()
assert ((probabilities >= 0) & (probabilities <= 1)).all()
assert df["SK_ID_CURR"].is_unique

# Lưu dữ liệu demo
df.to_csv(
    DEMO_DIR / "application_demo.csv",
    index=False
)

pd.concat([df.head(10), df.tail(10)]).to_csv(
    DEMO_DIR / "test_batch_demo.csv",
    index=False
)

threshold = float(config["threshold"])

print("Tao du lieu demo thanh cong!")
print("Kich thuoc:", df.shape)
print("So dac trung:", len(FEATURES))
print("So khach hang:", len(df))
print("Ma khach hang: 900001 - 900100")
print("So khach hang rui ro cao:", (probabilities >= threshold).sum())
print("So khach hang rui ro thap:", (probabilities < threshold).sum())
print("Thu muc luu:", DEMO_DIR)
