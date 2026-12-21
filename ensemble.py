import logging

import numpy as np

logger = logging.getLogger(__name__)


def get_ensemble_predictions(predictions):
	"""Получение предсказаний модели на основе усреднения предсказанных значений. Основной метод для получения
	предсказаний на тесте"""
	logger.info("Усреднение предсказаний")
	return np.mean(predictions, axis=0)
