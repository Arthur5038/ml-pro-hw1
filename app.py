from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "car_price_model.pickle"
TRAIN_PATH = BASE_DIR / "cars_train.csv"
st.set_page_config(page_title="Цена автомобиля", layout="wide")
st.title("Прогноз цены автомобиля")
pipeline = joblib.load(MODEL_PATH)
train_raw = pd.read_csv(TRAIN_PATH)
reference_year = int(pd.to_numeric(train_raw["year"], errors="coerce").max())

def parse_number(values):
    return pd.to_numeric(values.astype("string").str.extract(r"(\d+(?:\.\d+)?)", expand=False), errors="coerce")

def prepare_features(data):
    required = ["name", "year", "km_driven", "fuel", "seller_type", "transmission", "owner", "mileage", "engine", "max_power", "torque", "seats"]
    missing = sorted(set(required) - set(data.columns))
    if missing:
        raise ValueError("В CSV не хватает столбцов: " + ", ".join(missing))
    frame = data.copy()
    for column in ("year", "km_driven", "mileage", "engine", "max_power", "seats"):
        frame[column] = parse_number(frame[column])
    torque_text = frame["torque"].astype("string").fillna("")
    torque_value = parse_number(torque_text)
    is_kgm = torque_text.str.contains(r"kg\s*-?\s*m", case=False, regex=True)
    frame["torque"] = torque_value.where(~is_kgm, torque_value * 9.80665)
    frame["max_torque_rpm"] = pd.to_numeric(torque_text.str.extract(r"(?:@|\bat\b)\s*(\d+(?:\.\d+)?)", expand=False), errors="coerce")
    frame["brand"] = frame["name"].astype("string").str.split().str[0]
    frame["car_age"] = reference_year - frame["year"]
    frame["power_per_liter"] = frame["max_power"] / (frame["engine"] / 1000)
    return frame.drop(columns=["name", "selling_price"], errors="ignore")

left, right = st.columns(2)
with left:
    st.subheader("Распределение цен в обучающих данных")
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.histplot(train_raw["selling_price"], bins=40, ax=ax)
    ax.set_xlabel("Цена")
    ax.set_ylabel("Количество")
    st.pyplot(fig)
with right:
    st.subheader("Цена и год выпуска")
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.scatterplot(data=train_raw, x="year", y="selling_price", alpha=0.25, s=18, ax=ax)
    ax.set_xlabel("Год выпуска")
    ax.set_ylabel("Цена")
    st.pyplot(fig)

uploaded = st.file_uploader("Загрузите CSV с автомобилями", type="csv")
if uploaded is not None:
    try:
        raw_data = pd.read_csv(uploaded)
        predictions = pipeline.predict(prepare_features(raw_data))
        result = raw_data.copy()
        result["Прогноз цены"] = np.round(predictions, 0)
        st.subheader("Прогнозы")
        st.dataframe(result, use_container_width=True)
    except Exception as error:
        st.error(str(error))

preprocessor = pipeline.named_steps["preprocessor"]
model = pipeline.named_steps["model"]
feature_names = preprocessor.get_feature_names_out()
coefficients = pd.Series(model.coef_, index=feature_names)
top_coefficients = coefficients.loc[coefficients.abs().nlargest(15).index].sort_values()
st.subheader("Наиболее заметные коэффициенты модели")
fig, ax = plt.subplots(figsize=(9, 6))
top_coefficients.plot(kind="barh", ax=ax, color=["#b33a3a" if value < 0 else "#2c7a62" for value in top_coefficients])
ax.set_xlabel("Коэффициент после стандартизации")
ax.set_ylabel("Признак")
st.pyplot(fig)
