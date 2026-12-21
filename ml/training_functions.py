import logging

import numpy as np
from sklearn.model_selection import train_test_split, KFold
from sklearn.metrics import root_mean_squared_error, mean_absolute_error, r2_score
from sklearn.base import clone

from data import remove_outliers

logger = logging.getLogger(__name__)


def train(model, X, y, config):
	"""Выбирает стратегию обучения модели. use_cv - использовать ли кросс-валидацию"""
	use_cv = config["validation"]["use_cv"]

	if use_cv:
		return train_kfold(model, X, y, config)
	else:
		logger.info("Обучение модели с отдельной валидационной выборкой")
		return train_single_split(model, X, y, config)


def train_single_split(model, X, y, config):
	"""Обучение модели без разбиения на фолды"""
	X_train, X_val, y_train, y_val = train_test_split(
		X,
		y,
		test_size=config["validation"]["val_size"],
		random_state=config["seed"]
	)

	# удаляем выбросы из выборки для обучения, чтоб можно было оценить, улучшают ли они работу модели
	if config["data"]["remove_outliers"]:
		X_train, y_train = remove_outliers(X_train, y_train)

	model.fit(X_train, y_train)

	train_metrics = _evaluate(model, X_train, y_train)
	val_metrics = _evaluate(model, X_val, y_val)

	metrics = {
		**{f"train_{k}": v for k, v in train_metrics.items()},
		**{f"val_{k}": v for k, v in val_metrics.items()}
	}

	return model, metrics, None


def train_kfold(model, X, y, config, return_folds=False):
	"""Обучение модели с разбиением на фолды"""
	n_splits = config["validation"]["n_splits"]
	shuffle = config["validation"]["shuffle"]
	seed = config["seed"]

	logger.info("Обучение модели с KFold на %d фолдах", n_splits)
	skf = KFold(n_splits=n_splits, shuffle=shuffle, random_state=seed if shuffle else None)

	train_rmse = []
	val_rmse = []

	train_mae = []
	val_mae = []

	train_r2 = []
	val_r2 = []

	models = []
	oof_predictions = np.zeros(len(y))

	for fold, (train_idx, val_idx) in enumerate(skf.split(X, y), start=1):
		X_train, y_train = X.iloc[train_idx], y.iloc[train_idx]
		X_val, y_val = X.iloc[val_idx], y.iloc[val_idx]

		if config["data"]["remove_outliers"]:
			X_train, y_train = remove_outliers(X_train, y_train)

		fold_model = clone(model)

		fold_model.fit(X_train, y_train)

		train_metrics = _evaluate(fold_model, X_train, y_train)
		val_metrics = _evaluate(fold_model, X_val, y_val)

		logger.info(
			"Fold %d | Train RMSE: %.4f | Val RMSE: %.4f",
			fold,
			train_metrics["rmse"],
			val_metrics["rmse"]
		)

		train_rmse.append(train_metrics["rmse"])
		val_rmse.append(val_metrics["rmse"])

		train_mae.append(train_metrics["mae"])
		val_mae.append(val_metrics["mae"])

		train_r2.append(train_metrics["r2"])
		val_r2.append(val_metrics["r2"])

		models.append(fold_model)

		oof_predictions[val_idx] = fold_model.predict(X_val)

	metrics = {
		"train_rmse": np.mean(train_rmse),
		"val_rmse": np.mean(val_rmse),
		"cv_std": np.std(val_rmse),
		"train_mae": np.mean(train_mae),
		"val_mae": np.mean(val_mae),
		"train_r2": np.mean(train_r2),
		"val_r2": np.mean(val_r2)
	}

	if config["ensemble"]["active"] or return_folds:
		return models, metrics, oof_predictions

	logger.info("Обучение финальной модели на всей выборке")
	final_model = clone(model)

	if config["data"]["remove_outliers"]:
		X, y = remove_outliers(X, y)

	final_model.fit(X, y)

	return final_model, metrics, oof_predictions


def _evaluate(model, X, y):
	"""Оценивает качество обученной модели регрессии."""

	predictions = model.predict(X)

	return {
		"rmse": root_mean_squared_error(y, predictions),
		"mae": mean_absolute_error(
			np.expm1(y),
			np.expm1(predictions)
		),
		"r2": r2_score(y, predictions)
	}
