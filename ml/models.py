from importlib import import_module

from preprocessing import features

MODELS = {
    "linreg": ("sklearn.linear_model", "LinearRegression"),
    "ridge": ("sklearn.linear_model", "Ridge"),
    "lasso": ("sklearn.linear_model", "Lasso"),
    "elastic_net": ("sklearn.linear_model", "ElasticNet"),
    "knn": ("sklearn.neighbors", "KNeighborsRegressor"),
    "decision_tree": ("sklearn.tree", "DecisionTreeRegressor"),
    "random_forest": ("sklearn.ensemble", "RandomForestRegressor"),
    "catboost": ("catboost", "CatBoostRegressor"),
    "lightgbm": ("lightgbm", "LGBMRegressor"),
    "xgboost": ("xgboost", "XGBRegressor")
}


def get_model(name, config):
    """Создаёт модель с заданными гиперпараметрами"""
    if name not in MODELS:
        raise ValueError(f"Модель {name} не найдена")

    params = config["models"][name].copy()

    # решает баг catboost 1.2.10 с методом clone из sklearn.base
    if name == "catboost":
        cat_features = [
            *features.CATEGORICAL_FEATURES,
            *features.NUMERICAL_CATEGORICAL_FEATURES
        ]

        params["cat_features"] = tuple(cat_features)

    module_name, class_name = MODELS[name]
    model_class = getattr(import_module(module_name), class_name)

    return model_class(**params)
