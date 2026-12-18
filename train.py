import os
import boto3
import pandas as pd
import numpy as np
import pickle
from pathlib import Path
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

S3_BUCKET = "mlops26-course-bucket"
S3_KEY = "prepared/listings.csv"


#функция для загрузки данных из S3
def read_s3_csv(bucket=S3_BUCKET, key=S3_KEY):
    s3 = boto3.client(
        "s3",
        endpoint_url="https://storage.yandexcloud.net",
        aws_access_key_id=os.environ["AWS_ACCESS_KEY_ID"],
        aws_secret_access_key=os.environ["AWS_SECRET_ACCESS_KEY"],
        region_name="ru-central1",
    )

    response = s3.get_object(Bucket=bucket, Key=key)

    return pd.read_csv(response["Body"], dtype={"listing_id": str})

#функция для разделения данных по датам
def split_data(df):

    #обучающая выборка - март
    train = df[df["snapshot_date"] == "2026-03-21"].copy()

    #валидационная выборка - июнь без объявлений из train
    val = df[
        (df["snapshot_date"] == "2026-06-19") &
        (~df["listing_id"].isin(train["listing_id"]))
    ].copy()

    #тестовая выборка - сентябрь без объявлений из train и val
    test = df[
        (df["snapshot_date"] == "2026-09-17") &
        (~df["listing_id"].isin(train["listing_id"])) &
        (~df["listing_id"].isin(val["listing_id"]))
    ].copy()

    return train, val, test


#список признаков модели
NUMERIC_FEATURES = [
    "latitude", "longitude", "accommodates",
    "bathrooms", "bedrooms", "beds", "minimum_nights"
]

CATEGORICAL_FEATURES = [
    "neighbourhood_cleansed", "property_type", "room_type"
]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


#функция для создания Pipeline
def build_pipeline(max_iter=200, learning_rate=0.1):

    preprocessor = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), NUMERIC_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
         CATEGORICAL_FEATURES)
    ])

    model = TransformedTargetRegressor(
        regressor=HistGradientBoostingRegressor(
            max_iter=max_iter,
            learning_rate=learning_rate,
            random_state=42
        ),
        func=np.log1p,
        inverse_func=np.expm1
    )

    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])


#функция для расчета метрик качества
def evaluate_model(model, data):
    predictions = model.predict(data[FEATURES])

    return {
        "MAE": mean_absolute_error(data["price"], predictions),
        "RMSE": np.sqrt(mean_squared_error(data["price"], predictions)),
        "R2": r2_score(data["price"], predictions)
    }


#основной процесс обучения
def main():

    #загружаем данные
    df = read_s3_csv()

    #разделяем данные на выборки
    train, val, test = split_data(df)

    print("Train:", train.shape)
    print("Validation:", val.shape)
    print("Test:", test.shape)

    #создаем и обучаем Pipeline
    pipeline = build_pipeline()
    pipeline.fit(train[FEATURES], train["price"])

    #проверяем качество модели
    metrics = evaluate_model(pipeline, test)
    print("Метрики:", metrics)

    #сохраняем обученную модель
    model_path = Path("artifacts/model.pkl")
    model_path.parent.mkdir(parents=True, exist_ok=True)

    with open(model_path, "wb") as file:
        pickle.dump(pipeline, file)

    print("Модель сохранена:", model_path)


if __name__ == "__main__":
    main()