import numpy as np
import pickle

from train import FEATURES


def test_preprocessing(sample_data, trained_pipeline):

    #берем предобработку из обученного пайплайна
    preprocessor = trained_pipeline.named_steps["preprocessor"]

    #добавляем пропуск и категорию, которой не было при обучении
    X = sample_data[FEATURES].head(1).copy()
    X["bathrooms"] = np.nan
    X["room_type"] = "Unknown room"

    transformed = preprocessor.transform(X)

    #проверяем размерность и отсутствие пропусков
    assert transformed.shape == (1, 14)
    assert np.isfinite(transformed).all()

    #проверяем, что пропуск заменился медианой
    assert np.isclose(
        transformed[0, FEATURES.index("bathrooms")],
        sample_data["bathrooms"].median()
    )


def test_prediction(sample_data, trained_pipeline):

    #получаем предсказания модели
    predictions = trained_pipeline.predict(sample_data[FEATURES])

    #проверяем количество предсказаний
    assert len(predictions) == len(sample_data)

    #проверяем, что цены являются конечными положительными числами
    assert np.isfinite(predictions).all()
    assert (predictions > 0).all()


def test_save_load_model(sample_data, trained_pipeline, tmp_path):

    X = sample_data[FEATURES]

    #получаем предсказания до сохранения модели
    predictions_before = trained_pipeline.predict(X)

    #сохраняем модель во временную папку
    model_path = tmp_path / "model.pkl"

    with open(model_path, "wb") as file:
        pickle.dump(trained_pipeline, file)

    #загружаем сохраненную модель
    with open(model_path, "rb") as file:
        loaded_model = pickle.load(file)

    #получаем предсказания после загрузки
    predictions_after = loaded_model.predict(X)

    #проверяем, что предсказания совпадают
    np.testing.assert_allclose(predictions_before, predictions_after)