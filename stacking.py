import logging

import numpy as np
from sklearn.linear_model import ElasticNet, LinearRegression, Ridge
from sklearn.pipeline import Pipeline

from ensemble import get_ensemble_predictions
from ml.models import get_model
from preprocessing.preprocessing import get_preprocessor
from ml.training_functions import train as train_ml
from ml.predict import predict_all as predict_all_ml

logger = logging.getLogger(__name__)


def get_stacking_predictions(X, y, X_test, config):
	"""Получение предсказаний мета-модели"""
	X_meta_train, X_meta_test = _get_stacking_features(X, y, X_test, config)

	meta_model = _get_meta_model(config)

	logger.info("Обучение метамодели %s", config["stacking"]["meta_model"]["name"])
	meta_model.fit(X_meta_train, y)
	preds = meta_model.predict(X_meta_test)

	import pandas as pd

	df = pd.DataFrame(
		X_meta_train,
		columns=config["stacking"]["models"]
	)

	logger.debug("Корреляция предсказаний базовых моделей:\n%s", df.corr().round(3))

	return preds


def _get_stacking_features(X, y, X_test, config):
	"""Получение фич для мета-модели на основе результатов OOF предсказаний моделей"""
	model_names = config["stacking"]["models"]

	train_features = []
	test_features = []

	for model_name in model_names:
		logger.info("Обучение базовой модели: %s", model_name)
		if model_name == "mlp":
			oof_probs, test_probs = _get_dl_features(X, y, X_test, config)
		else:
			oof_probs, test_probs = _get_ml_features(model_name, X, y, X_test, config)

		train_features.append(oof_probs)
		test_features.append(test_probs)

	X_meta_train = np.column_stack(train_features)
	X_meta_test = np.column_stack(test_features)

	return X_meta_train, X_meta_test


def _get_meta_model(config):
	"""Создаёт метамодель с заданными гиперпараметрами"""
	meta_config = config["stacking"]["meta_model"]

	name = meta_config["name"]
	params = meta_config["params"]

	models = {
		"linreg": LinearRegression,
		"ridge": Ridge,
		"elastic_net": ElasticNet
	}

	if name not in models:
		raise ValueError(f"Неизвестная мета-модель: {name}")

	return models[name](**params)


def _get_ml_features(model_name, X, y, X_test, config):
	"""Получение предсказаний классический моделей"""
	model = get_model(model_name, config)

	pipeline = Pipeline([
		("preprocessor", get_preprocessor(model_name, config)),
		("model", model)
	])

	model, _, oof_predictions = train_ml(pipeline, X, y, config)

	test_predictions = predict_all_ml(model, X_test)

	return oof_predictions, get_ensemble_predictions(test_predictions)


def _get_dl_features(X, y, X_test, config):
	"""Получение предсказаний нейронной сети"""
	from dl.training_functions import train as train_dl
	from dl.predict import predict_all as predict_all_dl
	model, _, oof_predictions, _ = train_dl(X, y, config)

	test_predictions = predict_all_dl(model, X_test)

	return oof_predictions, get_ensemble_predictions(test_predictions)
