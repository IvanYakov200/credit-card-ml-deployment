from pathlib import Path

import pandas as pd


TARGET_COLUMN = "default.payment.next.month"


def load_credit_card_dataset(data_path: str) -> pd.DataFrame:
    """
    Загружает датасет Default of Credit Card Clients.

    Поддерживаются форматы:
    - .csv
    - .xls / .xlsx

    Возвращает DataFrame с нормализованными названиями колонок.
    """
    data_path = Path(data_path)

    if not data_path.exists():
        raise FileNotFoundError(f"Файл не найден: {data_path}")

    if data_path.suffix.lower() == ".csv":
        df = pd.read_csv(data_path)
    elif data_path.suffix.lower() in [".xls", ".xlsx"]:
        df = pd.read_excel(data_path, header=1)
    else:
        raise ValueError(
            "Неподдерживаемый формат файла. Используй .csv, .xls или .xlsx"
        )

    # Убираем лишние пробелы в названиях колонок
    df.columns = df.columns.astype(str).str.strip()

    # Иногда первая колонка называется ID или Unnamed: 0
    columns_to_drop = []
    for col in df.columns:
        if col.lower() in ["id", "unnamed: 0"]:
            columns_to_drop.append(col)

    if columns_to_drop:
        df = df.drop(columns=columns_to_drop)

    if TARGET_COLUMN not in df.columns:
        raise ValueError(
            f"Не найдена целевая колонка '{TARGET_COLUMN}'. "
            f"Доступные колонки: {list(df.columns)}"
        )

    return df