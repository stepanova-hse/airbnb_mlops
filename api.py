import pickle
import pandas as pd

from contextlib import asynccontextmanager
from fastapi import FastAPI, Request
from pydantic import BaseModel


#описываем данные, которые нужны модели для предсказания
class Listing(BaseModel):
    latitude: float
    longitude: float
    accommodates: int
    bathrooms: float | None = None
    bedrooms: float | None = None
    beds: float | None = None
    minimum_nights: float | None = None
    neighbourhood_cleansed: str
    property_type: str
    room_type: str


#создаем API и загружаем готовую модель
def create_app(model_path="artifacts/model.pkl"):

    @asynccontextmanager
    async def lifespan(app):
        with open(model_path, "rb") as file:
            app.state.model = pickle.load(file)
        yield

    app = FastAPI(lifespan=lifespan)

    #принимаем характеристики объявления и возвращаем прогноз цены
    @app.post("/predict")
    def predict(listing: Listing, request: Request):
        data = pd.DataFrame([listing.model_dump()])
        prediction = request.app.state.model.predict(data)

        return {"predicted_price": float(prediction[0])}

    return app


app = create_app()