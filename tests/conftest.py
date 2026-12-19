import numpy as np
import pandas as pd
import pytest

from train import build_pipeline, FEATURES


@pytest.fixture
def sample_data():

    #небольшой набор данных для тестирования
    return pd.DataFrame({
        "latitude": [51.51, 51.52, 51.49, 51.50, 51.53, 51.54],
        "longitude": [-0.12, -0.13, -0.14, -0.15, -0.16, -0.17],
        "accommodates": [2, 4, 1, 3, 2, 4],
        "bathrooms": [1, np.nan, 2, 1.5, 1, 2],
        "bedrooms": [1, 2, 1, 2, np.nan, 2],
        "beds": [1, 2, 1, 2, 1, 3],
        "minimum_nights": [1, 2, 1, 3, 2, 1],
        "neighbourhood_cleansed": [
            "Camden", "Camden", "Westminster",
            "Westminster", "Croydon", "Croydon"
        ],
        "property_type": ["Apartment", "House"] * 3,
        "room_type": ["Entire home/apt", "Private room"] * 3,
        "price": [120, 200, 80, 150, 100, 220]
    })


@pytest.fixture
def trained_pipeline(sample_data):

    #обучаем модель на небольшом наборе данных
    model = build_pipeline(max_iter=5, learning_rate=0.1)
    model.fit(sample_data[FEATURES], sample_data["price"])

    return model