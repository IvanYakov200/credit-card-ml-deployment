import json
import logging
from datetime import datetime, timezone
from pathlib import Path

from flask import Flask, jsonify, request

from app.model_handler import ModelHandler


LOG_DIR = Path("logs")
LOG_DIR.mkdir(exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)

logger = logging.getLogger("credit_default_api")

app = Flask(__name__)

AVAILABLE_MODELS = ["v1", "v2"]
DEFAULT_MODEL_VERSION = "v1"

model_handlers = {}


def get_model_handler(model_version: str) -> ModelHandler:
    """
    Загружает нужную версию модели и кэширует её в памяти.
    Это нужно, чтобы не читать .joblib с диска при каждом запросе.
    """
    if model_version not in model_handlers:
        model_handlers[model_version] = ModelHandler(
            model_path=Path(f"models/model_{model_version}.joblib"),
            columns_path=Path("models/feature_columns.json"),
        )

    return model_handlers[model_version]


def write_json_log(payload: dict) -> None:
    """
    Записывает события API в формате JSON Lines.

    В production такие логи можно отправлять в ELK, Loki или OpenSearch.
    """
    log_path = LOG_DIR / "api_requests.jsonl"

    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False) + "\n")


@app.route("/health", methods=["GET"])
def health():
    return jsonify(
        {
            "status": "healthy",
            "available_models": AVAILABLE_MODELS,
            "default_model_version": DEFAULT_MODEL_VERSION,
        }
    ), 200


@app.route("/predict", methods=["POST"])
def predict():
    started_at = datetime.now(timezone.utc).isoformat()

    try:
        data = request.get_json(force=True)

        if not isinstance(data, dict):
            return jsonify({"error": "Request body must be a JSON object"}), 400

        model_version = data.pop("model_version", DEFAULT_MODEL_VERSION)

        if model_version not in AVAILABLE_MODELS:
            return jsonify(
                {
                    "error": "Unknown model_version",
                    "available_models": AVAILABLE_MODELS,
                }
            ), 400

        ab_group = "control" if model_version == "v1" else "test"

        model_handler = get_model_handler(model_version)

        prediction, probability = model_handler.predict(data)

        response = {
            "prediction": int(prediction),
            "probability": float(probability),
            "model_version": model_version,
            "ab_group": ab_group,
        }

        write_json_log(
            {
                "timestamp": started_at,
                "endpoint": "/predict",
                "model_version": model_version,
                "ab_group": ab_group,
                "request": data,
                "response": response,
                "status": "success",
            }
        )

        return jsonify(response), 200

    except Exception as exc:
        logger.exception("Prediction failed")

        error_response = {
            "error": str(exc),
            "status": "error",
        }

        write_json_log(
            {
                "timestamp": started_at,
                "endpoint": "/predict",
                "error": str(exc),
                "status": "error",
            }
        )

        return jsonify(error_response), 400


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5001, debug=False)