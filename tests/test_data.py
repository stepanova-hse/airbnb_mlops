from io import BytesIO
from unittest.mock import Mock
import pandas as pd
import train


def test_read_s3_csv(monkeypatch):

    #создаем небольшую таблицу для проверки
    csv_data = b"listing_id,price\n001,100\n002,200\n"

    #имитируем ответ от S3
    s3 = Mock()
    s3.get_object.return_value = {"Body": BytesIO(csv_data)}

    #подставляем тестовые ключи вместо настоящих
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test_key_id")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test_access_key")

    #подменяем подключение к S3
    monkeypatch.setattr(train.boto3, "client", Mock(return_value=s3))

    #вызываем нашу функцию загрузки данных
    df = train.read_s3_csv("test-bucket", "sample.csv")

    #проверяем полученные данные
    assert df.shape == (2, 2)
    assert df["listing_id"].tolist() == ["001", "002"]
    assert df["price"].tolist() == [100, 200]

    #проверяем, что запрос отправлен с нужными параметрами
    s3.get_object.assert_called_once_with(
        Bucket="test-bucket",
        Key="sample.csv"
    )

def test_split_data():

    #создаем данные за три месяца с повторяющимися объявлениями
    df = pd.DataFrame({
        "listing_id": ["001", "002", "001", "003", "002", "003", "004"],
        "snapshot_date": [
            "2026-03-21",
            "2026-03-21",
            "2026-06-19",
            "2026-06-19",
            "2026-09-17",
            "2026-09-17",
            "2026-09-17"
        ],
        "price": [100, 150, 110, 200, 160, 210, 300]
    })

    #разделяем данные нашей функцией
    train_df, val_df, test_df = train.split_data(df)

    #проверяем, какие объявления остались в каждой выборке
    assert set(train_df["listing_id"]) == {"001", "002"}
    assert set(val_df["listing_id"]) == {"003"}
    assert set(test_df["listing_id"]) == {"004"}

    #проверяем даты в выборках
    assert set(train_df["snapshot_date"]) == {"2026-03-21"}
    assert set(val_df["snapshot_date"]) == {"2026-06-19"}
    assert set(test_df["snapshot_date"]) == {"2026-09-17"}