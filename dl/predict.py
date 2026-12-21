import logging

import numpy as np
import torch

from dl.data import to_tensor

logger = logging.getLogger(__name__)


@torch.no_grad()
def predict(trained_model, X_test):
	"""Получает предсказания одной нейросети"""
	model, preprocessor = trained_model

	model.eval()

	X_processed = preprocessor.transform(X_test)
	X_tensor = to_tensor(X_processed, torch.float32)

	predictions = model(X_tensor)

	return predictions.flatten().cpu().numpy()


def predict_all(trained_models, X_test):
	"""Получает предсказания всех нейросетей"""
	if isinstance(trained_models, tuple):
		trained_models = [trained_models]

	logger.info("Расчёт предсказаний для тестовой выборки. Нейросетей: %d", len(trained_models))
	return np.stack([
		predict(model, X_test)
		for model in trained_models
	], axis=0)
