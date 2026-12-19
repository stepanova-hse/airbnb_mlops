import pickle
import pytest

from fastapi.testclient import TestClient
from api import create_app
from train import FEATURES


def test_predict_api(sample_data, trained_pipeline, tmp_path):

    #сохраняем тестовую модель
    model_path = tmp_path / "model.pkl"

    with open(model_path, "wb") as file:
        pickle.dump(trained_pipeline, file)

    #берем одно объявление для проверки
    X = sample_data[FEATURES].head(1)
    payload = X.iloc[0].to_dict()

    #получаем предсказание напрямую из модели
    expected_price = trained_pipeline.predict(X)[0]

    #отправляем запрос к API
    with TestClient(create_app(model_path=model_path)) as client:
        response = client.post("/predict", json=payload)

    #проверяем, что запрос выполнен успешно
    assert response.status_code == 200

    #сравниваем ответ API с предсказанием модели
    assert response.json()["predicted_price"] == pytest.approx(expected_price)