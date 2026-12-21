import logging

import numpy as np

logger = logging.getLogger(__name__)


def predict(model, X_test):
    """Получает предсказания одной классической модели."""
    return model.predict(X_test)


def predict_all(models, X_test):
    """Получает предсказания всех классических моделей."""
    if not isinstance(models, list):
        models = [models]

    logger.info("Расчёт предсказаний для тестовой выборки. Моделей: %d", len(models))
    return np.stack([
        predict(model, X_test)
        for model in models
    ], axis=0)
