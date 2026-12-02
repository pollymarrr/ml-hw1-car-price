import pickle
from pathlib import Path
from threading import RLock

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st


ROOT = Path(__file__).parent
NUM_COLUMNS = ["year", "km_driven", "mileage", "engine", "max_power", "seats"]
CAT_COLUMNS = ["fuel", "seller_type", "transmission", "owner"]
LABELS = {
    "year": "Год выпуска", "km_driven": "Пробег, км",
    "mileage": "Экономичность, км/л или км/кг", "engine": "Объём двигателя, см³",
    "max_power": "Мощность, bhp", "seats": "Число мест",
    "fuel": "Топливо", "seller_type": "Тип продавца",
    "transmission": "Коробка передач", "owner": "Владение",
}


@st.cache_resource
def load_model():
    with (ROOT / "car_price_model.pickle").open("rb") as file:
        return pickle.load(file)


@st.cache_data
def load_data():
    return pd.read_csv(ROOT / "cars_eda.csv")


@st.cache_resource
def get_plot_lock():
    return RLock()


def prepare_input(data, model):
    # Числа и единицы измерения из загруженного CSV
    columns = model.feature_names_in_.tolist()
    missing = [column for column in columns if column not in data]
    if missing:
        raise ValueError("В CSV отсутствуют столбцы: " + ", ".join(missing))
    result = data[columns].copy()
    for column in NUM_COLUMNS:
        values = result[column].astype("string").str.strip().str.split().str[0]
        parsed = pd.to_numeric(values, errors="coerce")
        invalid = result[column].notna() & values.notna() & parsed.isna()
        if invalid.any():
            raise ValueError(f"В столбце {column} есть значения, которые не удалось прочитать как числа.")
        result[column] = parsed.astype(float)
    if np.isinf(result[NUM_COLUMNS].to_numpy()).any():
        raise ValueError("Числовые значения не должны содержать бесконечность.")
    if (result[NUM_COLUMNS] < 0).any().any():
        raise ValueError("Характеристики автомобиля не должны быть отрицательными.")
    encoder = model["preprocessor"].named_transformers_["cat"]
    for column, categories in zip(CAT_COLUMNS, encoder.categories_):
        result[column] = result[column].astype("string").str.strip()
        if not result[column].isin(categories).all():
            raise ValueError(f"Для {column} допустимы значения: {', '.join(categories)}.")
    seats = model["preprocessor"].named_transformers_["seats"]["encoder"].categories_[0]
    if not (result.seats.isna() | result.seats.isin(seats)).all():
        raise ValueError("Число мест должно быть одним из: " + ", ".join(str(int(x)) for x in seats))
    return result


def show_prediction(data, model):
    values = model.predict(prepare_input(data, model))
    if (values < 0).any():
        st.warning("Для некоторых строк получена отрицательная оценка, поскольку линейная модель не ограничивает цену снизу; такие прогнозы нельзя считать корректной стоимостью.")
    return values


st.set_page_config(page_title="Стоимость автомобиля", page_icon="🚘", layout="wide")
st.title("Стоимость автомобиля")
st.caption("Учебная модель на данных о продаже автомобилей, цены указаны в индийских рупиях (INR).")
model = load_model()
data = load_data()
left, middle, right = st.columns(3)
left.metric("R² на test", "0,626")
middle.metric("Ошибка в пределах 10%", "24,9%")
right.metric("Автомобилей в train", f"{len(data):,}".replace(",", " "))
st.caption("Результаты получены на отложенной выборке из 1000 автомобилей, поэтому прогноз служит ориентиром и не отражает текущие рыночные цены.")
predict_tab, csv_tab, eda_tab, weights_tab = st.tabs(["Один автомобиль", "CSV", "Данные и графики", "Коэффициенты"])

with predict_tab:
    st.subheader("Характеристики автомобиля")
    with st.form("car_form"):
        first, second = st.columns(2)
        values = {}
        defaults = {"year": 2018, "km_driven": 45000, "mileage": 20.5,
                    "engine": 1197, "max_power": 82.0}
        with first:
            for column, value in defaults.items():
                values[column] = st.number_input(LABELS[column], min_value=0 if isinstance(value, int) else 0.0,
                                                 value=value, key=column)
        with second:
            encoder = model["preprocessor"].named_transformers_["cat"]
            selected = ["Petrol", "Individual", "Manual", "First Owner"]
            for column, categories, default in zip(CAT_COLUMNS, encoder.categories_, selected):
                options = categories.tolist()
                values[column] = st.selectbox(LABELS[column], options, index=options.index(default))
            options = model["preprocessor"].named_transformers_["seats"]["encoder"].categories_[0].astype(int).tolist()
            values["seats"] = st.selectbox(LABELS["seats"], options, index=options.index(5))
        submitted = st.form_submit_button("Рассчитать стоимость", type="primary")
    if submitted:
        prediction = show_prediction(pd.DataFrame([values]), model)[0]
        st.metric("Прогноз стоимости, INR", f"{prediction:,.0f}".replace(",", " "))

with csv_tab:
    st.subheader("Прогноз для нескольких автомобилей")
    st.write("Загрузим CSV с названиями столбцов из примера, в котором числовые пропуски будут заполнены медианами train, а дополнительные столбцы останутся в результате.")
    example = data[model.feature_names_in_].head(3)
    st.download_button("Скачать пример CSV", example.to_csv(index=False).encode("utf-8"), "cars_example.csv", "text/csv")
    st.caption("Поддерживаются UTF-8, разделитель запятая или точка с запятой, числовые характеристики с единицами либо без них; категории нужно записывать как в примере.")
    uploaded = st.file_uploader("CSV с автомобилями", type=["csv"])
    if uploaded is not None:
        try:
            batch = pd.read_csv(uploaded, sep=None, engine="python")
            if batch.empty:
                raise ValueError("В CSV нет строк с автомобилями.")
            batch["predicted_price"] = show_prediction(batch, model)
            st.success(f"Рассчитано прогнозов: {len(batch)}")
            st.dataframe(batch, hide_index=True)
            st.download_button("Скачать прогнозы", batch.to_csv(index=False).encode("utf-8"), "predictions.csv", "text/csv")
        except (ValueError, UnicodeError, pd.errors.ParserError) as error:
            st.error(str(error))

with eda_tab, get_plot_lock():
    st.subheader("Обучающая выборка после обработки")
    st.caption("Графики построены по тем же 5840 строкам, которые использовались в ноутбуке после удаления повторов и заполнения пропусков.")
    chart = st.selectbox("График", ["Распределение цены", "Мощность и цена", "Цена и коробка передач", "Корреляции"])
    fig, ax = plt.subplots(figsize=(9, 5))
    if chart == "Распределение цены":
        log_scale = st.checkbox("Логарифмическая шкала цены", value=True)
        sns.histplot(data=data, x="selling_price", bins=40, log_scale=log_scale, ax=ax, color="#267d94")
        ax.set(xlabel="Цена, INR", ylabel="Количество автомобилей")
    elif chart == "Мощность и цена":
        sns.scatterplot(data=data, x="max_power", y="selling_price", alpha=0.3, s=18, ax=ax, color="#267d94")
        ax.set(xlabel="Мощность, bhp", ylabel="Цена, INR")
    elif chart == "Цена и коробка передач":
        sns.boxplot(data=data, x="transmission", y="selling_price", ax=ax, color="#82bdc6")
        ax.set(yscale="log", xlabel="Коробка передач", ylabel="Цена, INR (логарифмическая шкала)")
    else:
        sns.heatmap(data.select_dtypes(include="number").corr(), annot=True, fmt=".2f",
                    cmap="RdBu_r", center=0, vmin=-1, vmax=1, ax=ax)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

with weights_tab, get_plot_lock():
    st.subheader("Коэффициенты Ridge")
    coefficients = pd.Series(model["model"].coef_, index=model["preprocessor"].get_feature_names_out())
    group = st.radio("Группа признаков", ["Числовые", "Категории"], horizontal=True)
    numerical = coefficients.index.str.startswith("num__")
    shown = coefficients[numerical if group == "Числовые" else ~numerical].sort_values()
    shown.index = shown.index.str.replace(r"^.*?__", "", regex=True)
    fig, ax = plt.subplots(figsize=(9, max(3, len(shown) * 0.32)))
    ax.barh(shown.index, shown.values, color=["#267d94" if x >= 0 else "#d47c5a" for x in shown])
    ax.axvline(0, color="gray", linewidth=0.8)
    ax.set_xlabel("Коэффициент, INR")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.write("Для числовых признаков коэффициент соответствует изменению на одно стандартное отклонение, тогда как для категории он показывает разницу относительно исключённой базовой категории при остальных фиксированных признаках.")
    encoder = model["preprocessor"].named_transformers_["cat"]
    base = {column: categories[0] for column, categories in zip(CAT_COLUMNS, encoder.categories_)}
    base["seats"] = int(model["preprocessor"].named_transformers_["seats"]["encoder"].categories_[0][0])
    st.caption("Базовые категории: " + "; ".join(f"{column}: {value}" for column, value in base.items()))
    st.caption("Коэффициенты описывают связи внутри модели, поэтому их нельзя интерпретировать как причинное влияние характеристик на цену.")
