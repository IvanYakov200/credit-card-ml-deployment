import json
from pathlib import Path

import pandas as pd

from src.data_loader import TARGET_COLUMN, load_credit_card_dataset


def make_sample(
    data_path: str = "data/raw/default_of_credit_card_clients.csv",
    output_path: str = "sample_request.json",
):
    """
    Создаёт пример JSON-запроса для эндпоинта /predict.

    Берём первую строку из датасета, удаляем целевую переменную
    и сохраняем признаки в формате JSON.
    """
    df = load_credit_card_dataset(data_path)

    sample = df.drop(columns=[TARGET_COLUMN]).iloc[0].to_dict()

    # Приводим numpy-типы к обычным Python-типам,
    # чтобы json.dump не упал в драму.
    clean_sample = {}
    for key, value in sample.items():
        if pd.isna(value):
            clean_sample[key] = None
        elif isinstance(value, float):
            clean_sample[key] = float(value)
        elif isinstance(value, int):
            clean_sample[key] = int(value)
        else:
            try:
                clean_sample[key] = int(value)
            except Exception:
                try:
                    clean_sample[key] = float(value)
                except Exception:
                    clean_sample[key] = value

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(clean_sample, f, indent=2, ensure_ascii=False)

    print(f"Sample request saved to {output_path}")


if __name__ == "__main__":
    make_sample()