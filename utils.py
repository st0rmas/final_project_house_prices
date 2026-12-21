import logging
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml

logger = logging.getLogger(__name__)


def save_results(test, predictions, metrics, model_name, model, config,
                 history=None, analysis=None, *, predictions_are_log=False):
    """Сохраняет запуск. По умолчанию predictions уже содержат цены в долларах."""
    output = config["output"]
    output_dir = Path(output["dir"])
    now = datetime.now()
    experiment_name = f"{model_name}_{now:%Y%m%d_%H%M%S_%f}"
    experiment_dir = output_dir / output["tracking_dir"] / experiment_name

    prices = np.asarray(predictions, dtype=float)
    if prices.shape == (len(test), 1):
        prices = prices[:, 0]
    if prices.shape != (len(test),):
        raise ValueError("Для каждого дома нужна ровно одна предсказанная цена.")
    if predictions_are_log:
        prices = np.expm1(prices)
    if not np.isfinite(prices).all() or (prices <= 0).any():
        raise ValueError("Проверь предсказания. Все цены должны быть конечными и положительными.")

    params = get_experiment_params(model_name, config)
    experiment_dir.mkdir(parents=True, exist_ok=False)
    _save_experiment(model_name, metrics, config, experiment_dir, now, params)
    _save_submission(test, prices, experiment_dir)

    metrics_path = Path(output.get("metrics_path", output_dir / "metrics.csv"))
    _save_metrics(metrics, model_name, config, metrics_path, experiment_name, now)

    if output["save_best_model"] and model is not None:
        _save_model(model, model_name, config, output_dir)

    if history is not None:
        _save_history(history, config, output_dir, experiment_name)

    if analysis is not None:
        _save_analysis(analysis, output_dir, experiment_name)

    logger.info("Результаты эксперимента сохранены в %s", experiment_dir)
    return experiment_dir


def get_experiment_params(model_name, config):
    """Извлекает только настройки выбранной модели или участников стекинга."""
    if model_name == "mlp":
        return config["mlp"]

    if model_name == "stacking":
        stacking = config["stacking"]
        if "stacking" in stacking["models"]:
            raise ValueError("Стекинг не может быть собственной базовой моделью.")
        return {
            **stacking,
            "models": {
                name: get_experiment_params(name, config)
                for name in stacking["models"]
            },
        }

    if model_name not in config["models"]:
        raise ValueError(f"В секции models нет параметров для {model_name!r}.")
    return config["models"][model_name]


def _save_experiment(model_name, metrics, config, experiment_dir, now=None, params=None):
    """Записывает время, модель, режим ансамбля и гиперпараметры из конфига."""
    experiment = {
        "experiment": {
            "model_name": model_name,
            "created_at": (now or datetime.now()).isoformat(timespec="seconds"),
        },
        "ensemble": config["ensemble"],
        "config_params": get_experiment_params(model_name, config) if params is None else params,
        "metrics": metrics
    }
    path = Path(experiment_dir) / "experiment.yaml"
    with path.open("w", encoding="utf-8") as file:
        yaml.safe_dump(experiment, file, allow_unicode=True, sort_keys=False, indent=2)


def _save_submission(test, prices, experiment_dir):
    """Сохраняет цены в исходном порядке строк тестовой выборки."""
    submission = pd.DataFrame({
        "Id": test["Id"].to_numpy(),
        "SalePrice": prices,
    })
    path = experiment_dir / f"submission_{experiment_dir.name}.csv"
    submission.to_csv(path, index=False)
    logger.info("Сабмит сохранён в %s", path)


def _save_metrics(metrics, model_name, config, metrics_path, experiment_name, now):
    """Добавляет запуск в общую таблицу, сохраняя прежние столбцы."""
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    results = pd.DataFrame([{
        "experiment": experiment_name,
        "model": model_name,
        "date": now.isoformat(timespec="seconds"),
        "use_cv": config["validation"]["use_cv"],
        **metrics,
    }])
    if metrics_path.exists() and metrics_path.stat().st_size:
        previous = pd.read_csv(metrics_path)
        results = pd.concat([previous, results], ignore_index=True)

    temp_path = metrics_path.with_name(f".{experiment_name}.tmp")
    results.to_csv(temp_path, index=False)
    temp_path.replace(metrics_path)
    logger.info("Метрики сохранены в %s", metrics_path)


def _save_model(model, model_name, config, output_dir):
    """Сохраняет последнюю обученную модель по заданному пути."""
    models_dir = output_dir / config["output"]["models_dir"]
    models_dir.mkdir(parents=True, exist_ok=True)

    if model_name == "mlp":
        import torch
        torch.save(model, models_dir / "best_mlp.pt")
    else:
        joblib.dump(model, models_dir / f"best_{model_name}.joblib")


def _save_history(history, config, output_dir, experiment_name):
    """Сохраняет графики обучения нейронной сети."""
    from dl.visualization import save_learning_curves

    plots_dir = output_dir / config["output"]["plots_dir"]
    plots_dir.mkdir(parents=True, exist_ok=True)
    save_learning_curves(history, str(plots_dir / experiment_name))


def _save_analysis(analysis, output_dir, experiment_name):
    """Сохраняет анализ OOF-предсказаний."""
    analytics_dir = output_dir / "analytics"
    analytics_dir.mkdir(parents=True, exist_ok=True)
    analysis.to_csv(analytics_dir / f"{experiment_name}_oof.csv", index=False)


def validate_config(config):
    if not 0 <= config["mlp"]["dropout"] <= 1:
        raise ValueError("Значение dropout должно быть в диапазоне [0.0, 1.0]")

    if config["ensemble"]["active"] and not config["validation"]["use_cv"]:
        raise ValueError("Для ансамблирования по фолдам необходимо включить CV")


def log_model(trained_models):
    """Логирует структуру одной обученной модели."""
    model = trained_models[0] if isinstance(trained_models, list) else trained_models
    if isinstance(model, tuple):
        model, _ = model
    logger.info("Структура модели:\n%s", model)
