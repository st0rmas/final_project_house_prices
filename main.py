import argparse
import logging
from pathlib import Path

from sklearn.pipeline import Pipeline

from config import load_config
from data import load_data
from download_data import download_data
from ensemble import get_ensemble_predictions
from logger import setup_logging
from ml.models import MODELS, get_model
from ml.predict import predict_all
from ml.training_functions import train
from preprocessing.preprocessing import get_preprocessor
from utils import log_model, save_results, validate_config

logger = logging.getLogger(__name__)


def parse_args(config):
	"""Парсинг аргументов командной строки"""
	parser = argparse.ArgumentParser(description="Обучение моделей House Prices")
	parser.add_argument("--archive", type=Path, help="ZIP-архив с данными House Prices")

	group = parser.add_mutually_exclusive_group()
	models = [*MODELS, "mlp", "stacking"]
	group.add_argument("--model", choices=models, default=config["model"])
	group.add_argument("--stacking", dest="model", action="store_const", const="stacking")
	args = parser.parse_args()
	if args.model not in models:
		parser.error(f"Неизвестная модель в config.yaml: {args.model}")
	return args


def run_ml(model_name, X, y, X_test, config):
	"""Запускает обучение классической модели"""
	model = get_model(model_name, config)

	pipeline = Pipeline([
		("preprocessor", get_preprocessor(model_name, config)),
		("model", model)
	])

	model, metrics, _ = train(pipeline, X, y, config)

	predictions = predict_all(model, X_test)

	predictions = get_ensemble_predictions(predictions)

	return predictions, metrics, model


def run_nn(X, y, X_test, config):
	"""Запускает обучение нейронной сети"""
	from dl.training_functions import train
	from dl.predict import predict_all

	model, metrics, _, histories = train(X, y, config)

	predictions = predict_all(model, X_test)
	predictions = get_ensemble_predictions(predictions)

	return predictions, metrics, model, histories


def main():
	config = load_config()
	args = parse_args(config)

	model_name = args.model
	setup_logging(config, model_name)

	logger.info("Модель: %s", model_name)

	validate_config(config)
	if model_name == "stacking" and not config["validation"]["use_cv"]:
		raise ValueError("Для стекинга необходимо включить CV")

	download_data(config, args.archive, training_only=True)
	X, y, X_test = load_data(config)
	logger.info("Загружено строк для обучения: %d, для теста: %d", len(X), len(X_test))

	histories = None
	analysis = None

	if model_name == "stacking":
		from stacking import get_stacking_predictions

		predictions = get_stacking_predictions(X, y, X_test, config)

		metrics = {}
		model = None

	elif model_name == "mlp":
		predictions, metrics, model, histories = run_nn(X, y, X_test, config)

	else:
		predictions, metrics, model = run_ml(model_name, X, y, X_test, config)

	metrics = {
		key: round(float(value), 4)
		for key, value in metrics.items()
	}

	if model is not None:
		log_model(model)

	if metrics:
		logger.info("Метрики: %s", metrics)

	save_results(
		X_test,
		predictions,
		metrics,
		model_name,
		model,
		config,
		histories,
		analysis,
		predictions_are_log=True
	)


if __name__ == "__main__":
	try:
		main()
	except Exception:
		logger.exception("Ошибка при выполнении эксперимента")
		raise SystemExit(1) from None
