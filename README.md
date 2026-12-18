\# Airbnb MLOps

Учебный проект по ML/DLOps



\## Цель проекта

Создание полного жизненного цикла ML-модели



\## Источник данных

Inside Airbnb



Данные хранятся в Яндекс Облаке (S3):



\- Bucket: mlops26-course-bucket

\- Key: prepared/listings.csv

Для обучения используются данные за март 2026 года,
для валидации — за июнь, для тестирования — за сентябрь.
Пересечения объявлений между выборками исключены.



\## Настройка окружения



Для работы используется Python 3.11 и JupyterLab



```bash
conda create -n mlops26 python=3.11 -y
conda activate mlops26
pip install -r requirements.txt
python -m ipykernel install --user --name mlops26
```



\## Доступ к данным



Для подключения к S3 необходимо указать ключи доступа

через переменные окружения.



В Miniforge Prompt:



```cmd

set /p AWS\_ACCESS\_KEY\_ID="Сюда вводим KEY\_ID: "

set /p AWS\_SECRET\_ACCESS\_KEY="Сюда вводим ACCESS\_KEY: "

```



Ключи доступа не добавляются в Git.



\## Запуск проекта



Запустить JupyterLab из папки проекта:



```bash

jupyter lab

```

## Структура проекта

- 01_read_data.ipynb - чтение данных из S3
- 01_training.ipynb - подготовка данных, обучение и сравнение моделей
- requirements.txt - необходимые библиотеки
- data/ -локальная копия данных
- 02_pipeline.ipynb - создание, обучение и сохранение Pipeline
- artifacts/ - папка для хранения обученной модели
- train.py - скрипт обучения и сохранения модели
- Dockerfile.train - Docker образ для обучения
- compose.yaml - настройка запуска контейнеров
- .dockerignore - файлы, исключаемые при сборке Docker образа
- api.py - API для получения предсказаний
- Dockerfile.api - Docker-образ для запуска API

## Модель

В ходе обучения были сравнены случайный лес и градиентный
бустинг, а также проверено влияние логарифмирования цены
на качество модели.

По результатам сравнения выбран градиентный бустинг
с логарифмированием цены.

Основная метрика качества - MAE.

## Сохранение модели

Предобработка данных и модель объединены в sklearn Pipeline.

При выполнении ноутбука 02_pipeline.ipynb создается файл
artifacts/model.pkl.

Сохраненную модель можно загрузить и использовать для получения
предсказаний без повторного обучения.

## Обучение модели через Docker

Перед запуском необходимо запустить Docker Desktop
и задать переменные окружения с ключами доступа к S3.

```bash
docker compose up --build train
```

Контейнер загружает данные, обучает модель, рассчитывает
метрики качества и сохраняет модель в Docker volume model_data.

После завершения обучения контейнер останавливается.


## Запуск обучения и API

Для запуска всего проекта используется команда:

```bash
docker compose up --build
```

Сначала запускается контейнер обучения, затем модель
сохраняется в общем volume и запускается API.

Для проверки API нужно открыть:
http://127.0.0.1:8000/docs

Выбрать POST /predict, нажать Try it out и отправить запрос.

Пример запроса:

```json
{
  "latitude": 51.5111,
  "longitude": -0.19825,
  "accommodates": 2,
  "bathrooms": 1,
  "bedrooms": 1,
  "beds": 1,
  "minimum_nights": 4,
  "neighbourhood_cleansed": "Kensington and Chelsea",
  "property_type": "Entire rental unit",
  "room_type": "Entire home/apt"
}
```

Пример ответа:

```json
{
  "predicted_price": 252.87459350579456
}
```

Для остановки контейнеров используется команда:

```bash
docker compose down
```
