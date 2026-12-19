import streamlit as st
import pandas as pd

from pathlib import Path
from train import read_s3_csv, split_data, build_pipeline, FEATURES


st.set_page_config(page_title="Airbnb", layout="wide")
st.title("Прогноз стоимости аренды Airbnb")


@st.cache_resource
def prepare_model():

    #загружаем данные
    local_path = Path("data/listings.csv")

    if local_path.exists():
        df = pd.read_csv(local_path, dtype={"listing_id": str})
    else:
        df = read_s3_csv()
        local_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(local_path, index=False)

    #разделяем данные на выборки
    train, val, test = split_data(df)

    #обучаем модель с параметрами из ДЗ1
    model = build_pipeline(max_iter=200, learning_rate=0.1)
    model.fit(train[FEATURES], train["price"])

    #получаем прогнозы на тестовой выборке для дальнейшего сравнения
    baseline_predictions = model.predict(test[FEATURES])

    return model, baseline_predictions


with st.spinner("Подготовка модели..."):
    model, baseline_predictions = prepare_model()

st.success("Модель готова к работе")


st.subheader("Загрузка данных")

uploaded_file = st.file_uploader(
    "Загрузите CSV с объявлениями",
    type=["csv"]
)

if uploaded_file is None:
    st.stop()

#читаем загруженный файл
new_data = pd.read_csv(uploaded_file, dtype={"listing_id": str})

#проверяем наличие необходимых колонок
missing_columns = [
    col for col in FEATURES if col not in new_data.columns
]

if missing_columns:
    st.error("Отсутствуют колонки: " + ", ".join(missing_columns))
    st.stop()

if new_data.empty:
    st.error("Загруженный файл не содержит данных")
    st.stop()

#получаем прогноз стоимости аренды
predictions = model.predict(new_data[FEATURES])

#добавляем прогнозы в таблицу
results = new_data.copy()
results["predicted_price"] = predictions

st.subheader("Результаты прогнозирования")
st.dataframe(results.head(20))


#основные показатели по прогнозам
st.subheader("Статистика по прогнозам")

col1, col2, col3, col4, col5 = st.columns(5)

col1.metric("Объявлений", len(results))
col2.metric("Средняя цена", round(predictions.mean(), 2))
col3.metric("Медианная цена", round(results["predicted_price"].median(), 2))
col4.metric("Минимальная  цена", round(predictions.min(), 2))
col5.metric("Максимальная  цена", round(predictions.max(), 2))

#возможность скачать результаты
st.download_button(
    label="Скачать прогнозы",
    data=results.to_csv(index=False).encode("utf-8"),
    file_name="predictions.csv",
    mime="text/csv"
)



st.subheader("Сравнение распределений прогнозов")

#задаем одинаковые интервалы цен для обеих выборок
bins = [0, 50, 100, 150, 200, 300, 500, 1000, float("inf")]
labels = [
    "0–50", "50–100", "100–150", "150–200",
    "200–300", "300–500", "500–1000", "1000+"
]

#считаем долю объявлений в каждом интервале
baseline_dist = pd.cut(
    pd.Series(baseline_predictions), bins=bins, labels=labels,
    include_lowest=True
).value_counts(normalize=True, sort=False) * 100

new_dist = pd.cut(
    pd.Series(predictions), bins=bins, labels=labels,
    include_lowest=True
).value_counts(normalize=True, sort=False) * 100

#сравниваем распределения
comparison = pd.DataFrame({
    "Baseline": baseline_dist,
    "Новые данные": new_dist
})

st.bar_chart(
    comparison,
    stack=False,
    x_label="Диапазон цены",
    y_label="Доля объявлений, %"
)

st.caption("Baseline - прогнозы на тестовой выборке из ДЗ1.")

st.subheader("Медианная стоимость аренды по типу комнаты ")

#смотрим прогнозы в разрезе типа арендуемого жилья
room_prices = results.groupby("room_type")["predicted_price"].median()

st.bar_chart(
    room_prices,
    x_label="Тип комнаты",
    y_label="Медианная цена"
)