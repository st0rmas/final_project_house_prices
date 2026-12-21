import logging
from copy import deepcopy

import numpy as np
import torch
from sklearn.metrics import root_mean_squared_error, mean_absolute_error, r2_score

from sklearn.model_selection import train_test_split, KFold
from torch.optim import lr_scheduler

from data import remove_outliers
from dl.factories import get_optimizer, get_loss, get_scheduler
from dl.predict import predict
from preprocessing.preprocessing import get_preprocessor
from dl.models import MLP
from dl.data import get_dataloader

logger = logging.getLogger(__name__)


def train(X, y, config):
	"""Выбирает стратегию обучения нейросети"""
	use_cv = config["validation"]["use_cv"]

	if use_cv:
		return train_kfold(X, y, config)
	else:
		logger.info("Обучение нейросети с отдельной валидационной выборкой")
		return train_single_split(X, y, config)


def train_epochs(model, train_loader, val_loader,
				 optimizer, criterion, scheduler, config):
	"""Обучает нейросеть в течение заданного количества эпох"""
	epochs = config["mlp"]["epochs"]

	metrics = {}
	history = {
		"train_rmse": [],
		"val_rmse": [],
		"train_loss": [],
		"val_loss": []
	}

	best_rmse = float("inf")
	best_state_dict = None
	best_metrics = None
	best_epoch = -1

	epochs_without_improvement = 0
	early_stopping_enabled = (config["mlp"]["early_stopping"]["enabled"] and val_loader is not None)
	patience = config["mlp"]["early_stopping"]["patience"]
	min_delta = config["mlp"]["early_stopping"]["min_delta"]

	for epoch in range(epochs):
		model.train()

		for x, y in train_loader:
			predictions = model(x)
			loss = criterion(predictions, y)

			optimizer.zero_grad()
			loss.backward()
			optimizer.step()

		train_metrics = evaluate(model, train_loader, criterion)

		metrics = {
			f"train_{key}": value
			for key, value in train_metrics.items()
		}

		if val_loader is None:
			if scheduler is not None:
				if not isinstance(scheduler, lr_scheduler.ReduceLROnPlateau):
					scheduler.step()

			logger.debug(
				"Эпоха %d/%d | Обучение: Loss %.4f, RMSE %.4f",
				epoch + 1, epochs, train_metrics["loss"], train_metrics["rmse"]
			)
			continue

		if val_loader is not None:
			val_metrics = evaluate(model, val_loader, criterion)

		if scheduler is not None:
			if isinstance(scheduler, lr_scheduler.ReduceLROnPlateau):
				if val_loader is not None:
					scheduler.step(val_metrics["rmse"])
			else:
				scheduler.step()

		metrics.update({
			f"val_{key}": value
			for key, value in val_metrics.items()
		})

		# добавляем метрики в историю
		for key, value in metrics.items():
			if key in history:
				history[key].append(value)

		# Проверяем, не улучшился ли RMSE, чтоб получить лучшую модель. Используем min_delta,
		# чтоб проверять, что метрика минимум улучшилась на заданное значение
		val_rmse = val_metrics["rmse"]
		value = best_rmse - min_delta if early_stopping_enabled else best_rmse

		if val_rmse < value:
			best_rmse = val_rmse
			best_state_dict = deepcopy(model.state_dict())
			best_metrics = metrics.copy()
			best_epoch = epoch + 1

			epochs_without_improvement = 0
		else:
			epochs_without_improvement += 1

		if early_stopping_enabled:
			if epochs_without_improvement == patience:
				logger.info("Досрочная остановка на эпохе %d", epoch + 1)
				break

		logger.debug(
			"Эпоха %d/%d | Обучение: loss %.4f, rmse %.4f, mae %.4f, r2 %.4f | "
			"Валидация: loss %.4f, rmse %.4f, mae %.4f, r2 %.4f | learning_rate: %g",
			epoch + 1, epochs, train_metrics["loss"], train_metrics["rmse"], train_metrics["mae"], train_metrics["r2"],
			val_metrics["loss"], val_metrics["rmse"], val_metrics["mae"], val_metrics["r2"],
			optimizer.param_groups[0]["lr"]
		)

	if best_state_dict is not None:
		model.load_state_dict(best_state_dict)
		metrics = best_metrics
		metrics["best_epoch"] = best_epoch
		history["best_epoch"] = best_epoch

	return model, metrics, history

@torch.no_grad()
def evaluate(model, loader, criterion):
    """Рассчитывает метрики модели с зафиксированными весами"""

    model.eval()

    all_predictions = []
    all_targets = []
    loss_sum = 0.0

    for x, y in loader:
        predictions = model(x)
        loss = criterion(predictions, y)

        loss_sum += loss.item() * y.size(0)

        all_predictions.append(predictions)
        all_targets.append(y)

    all_predictions = torch.cat(all_predictions).cpu().numpy()
    all_targets = torch.cat(all_targets).cpu().numpy()

    loss = loss_sum / len(all_targets)

    return _calculate_metrics(all_targets, all_predictions, loss)

def train_fold(X_train, y_train, config, X_val=None, y_val=None):
	"""Подготавливает данные и обучает независимую нейросеть."""
	params = config["mlp"]

	torch.manual_seed(config["seed"])

	# Препроцессор
	preprocessor = get_preprocessor("mlp", config)

	X_train = preprocessor.fit_transform(X_train)

	# Лоадеры
	train_loader = get_dataloader(
		X_train,
		y_train,
		batch_size=params["batch_size"],
		shuffle=True
	)

	val_loader = None

	if X_val is not None:
		X_val = preprocessor.transform(X_val)

		val_loader = get_dataloader(
			X_val,
			y_val,
			batch_size=params["batch_size"],
			shuffle=False
		)

	# Модель
	model = MLP(input_size=X_train.shape[1], config=config)

	torch.nn.init.constant_(model.net[-1].bias, float(y_train.mean()))

	# Компоненты обучения
	optimizer_params = params["optimizer"]
	optimizer = get_optimizer(optimizer_params["name"], model, **optimizer_params["params"])

	criterion_params = params["loss"]
	criterion = get_loss(criterion_params["name"], **criterion_params["params"])

	scheduler_config = params["scheduler"]
	scheduler = None

	if scheduler_config["enabled"]:
		scheduler = get_scheduler(
			scheduler_config["name"],
			optimizer,
			**scheduler_config["params"]
		)

	model, metrics, history = train_epochs(
		model=model,
		train_loader=train_loader,
		val_loader=val_loader,
		optimizer=optimizer,
		criterion=criterion,
		scheduler=scheduler,
		config=config
	)

	return (model, preprocessor), metrics, history


def train_single_split(X, y, config):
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

	model, metrics, history = train_fold(
		X_train,
		y_train,
		config,
		X_val,
		y_val
	)

	return model, metrics, None, [history]


def train_kfold(X, y, config, return_folds=False):
	"""Кросс-валидация и обучение финальной модели"""
	n_splits = config["validation"]["n_splits"]
	shuffle = config["validation"]["shuffle"]
	seed = config["seed"]

	logger.info("Обучение нейросети с KFold на %d фолдах", n_splits)
	skf = KFold(
		n_splits=n_splits,
		shuffle=shuffle,
		random_state=seed if shuffle else None
	)

	train_rmse, train_mae, train_r2 = [], [], []
	val_rmse, val_mae, val_r2 = [], [], []

	train_losses = []
	val_losses = []

	histories = []
	models = []

	oof_predictions = np.zeros(len(y))

	for fold, (train_idx, val_idx) in enumerate(skf.split(X, y), start=1):
		logger.info("Обучение нейросети на фолде %d из %d", fold, n_splits)
		X_train, y_train = X.iloc[train_idx], y.iloc[train_idx]
		X_val, y_val = X.iloc[val_idx], y.iloc[val_idx]

		# удаляем выбросы из выборки для обучения, чтоб можно было оценить, улучшают ли они работу модели
		if config["data"]["remove_outliers"]:
			X_train, y_train = remove_outliers(X_train, y_train)

		fold_model, fold_metrics, fold_history = train_fold(
			X_train,
			y_train,
			config,
			X_val,
			y_val
		)

		logger.info("Fold %d | Train RMSE: %.4f | Val RMSE: %.4f",
					fold, fold_metrics["train_rmse"], fold_metrics["val_rmse"])

		train_rmse.append(fold_metrics["train_rmse"])
		val_rmse.append(fold_metrics["val_rmse"])

		train_mae.append(fold_metrics["train_mae"])
		val_mae.append(fold_metrics["val_mae"])

		train_r2.append(fold_metrics["train_r2"])
		val_r2.append(fold_metrics["val_r2"])

		train_losses.append(fold_metrics["train_loss"])
		val_losses.append(fold_metrics["val_loss"])

		histories.append(fold_history)
		models.append(fold_model)

		oof_predictions[val_idx] = predict(
			fold_model,
			X_val
		)

	metrics = {
		"train_rmse": np.mean(train_rmse),
		"val_rmse": np.mean(val_rmse),
		"cv_std": np.std(val_rmse),
		"train_mae": np.mean(train_mae),
		"val_mae": np.mean(val_mae),
		"train_r2": np.mean(train_r2),
		"val_r2": np.mean(val_r2),
		"train_loss": np.mean(train_losses),
		"val_loss": np.mean(val_losses)
	}

	if config["ensemble"]["active"] or return_folds:
		return models, metrics, oof_predictions, histories

	logger.info("Обучение финальной нейросети на всей выборке")

	if config["data"]["remove_outliers"]:
		X, y = remove_outliers(X, y)

	final_model, _, _ = train_fold(X, y, config)

	return final_model, metrics, oof_predictions, histories


def _calculate_metrics(y_true, y_pred, loss):
	return {
		"rmse": root_mean_squared_error(y_true, y_pred),
		"mae": mean_absolute_error(
			np.expm1(y_true),
			np.expm1(y_pred)
		),
		"r2": r2_score(y_true, y_pred),
		"loss": loss
	}
