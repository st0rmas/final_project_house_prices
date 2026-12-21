from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
	FunctionTransformer, OneHotEncoder, OrdinalEncoder, StandardScaler,
)
import numpy as np

import preprocessing.features as features
from preprocessing.transformers import HousePricesTransformer


def _ordinal_transformer(scale=False):
	return Pipeline([
		("imputer", SimpleImputer(strategy="constant", fill_value="Missing")),
		("encoder", OrdinalEncoder(
			categories=[features.ORDINAL_MAPPING[c] for c in features.ORDINAL_FEATURES],
			handle_unknown="use_encoded_value",
			unknown_value=-1,
		)),
		("scaler", StandardScaler() if scale else "passthrough"),
	])


def log_transform(X):
	"""Логарифмирует выбранные числовые признаки"""
	X = X.copy()

	log_features = [
		col for col in features.LOG_FEATURES
		if col in X.columns
	]

	X[log_features] = np.log1p(X[log_features])

	return X


def get_onehot_preprocessor(scale=True):
	"""Заполняет пропуски и кодирует признаки"""

	numerical_transformer = Pipeline([
		("log_transform", FunctionTransformer(
			log_transform,
			feature_names_out="one-to-one"
		) if scale else "passthrough"),
		("imputer", SimpleImputer(strategy="median")),
		("scaler", StandardScaler() if scale else "passthrough")
	])

	categorical_transformer = Pipeline([
		("imputer", SimpleImputer(
			strategy="constant",
			fill_value="Missing"
		)),
		("encoder", OneHotEncoder(handle_unknown="ignore"))
	])

	ordinal_transformer = Pipeline([
		("imputer", SimpleImputer(
			strategy="constant",
			fill_value="Missing"
		)),
		("encoder", OrdinalEncoder(
			categories=list(features.ORDINAL_MAPPING.values()),
			handle_unknown="use_encoded_value",
			unknown_value=-1
		)),
		("scaler", StandardScaler() if scale else "passthrough")
	])

	numerical_categorical_transformer = Pipeline([
		("imputer", SimpleImputer(strategy="most_frequent")),
		("encoder", OneHotEncoder(handle_unknown="ignore"))
	])

	return ColumnTransformer(
		transformers=[
			(
				"num",
				numerical_transformer,
				features.NUMERICAL_FEATURES
			),
			(
				"cat",
				categorical_transformer,
				features.CATEGORICAL_FEATURES
			),
			(
				"ord",
				ordinal_transformer,
				features.ORDINAL_FEATURES
			),
			(
				"num_cat",
				numerical_categorical_transformer,
				features.NUMERICAL_CATEGORICAL_FEATURES
			)
		],
		remainder="drop"
	)


def prepare_categorical_features(X):
	"""Возвращает строковые категории для CatBoost"""
	return X.astype("string").fillna("Missing").astype(str)


def get_catboost_preprocessor():
	"""Сохраняет имена столбцов и нативные категории CatBoost"""
	categorical = FunctionTransformer(
		prepare_categorical_features, feature_names_out="one-to-one"
	)
	return ColumnTransformer([
		("num", "passthrough", features.NUMERICAL_FEATURES),
		("cat", categorical, features.CATEGORICAL_FEATURES),
		("ord", _ordinal_transformer(), features.ORDINAL_FEATURES),
		("num_cat", categorical, features.NUMERICAL_CATEGORICAL_FEATURES),
	], remainder="drop", verbose_feature_names_out=False).set_output(transform="pandas")


PREPROCESSORS = {
	"scaled_onehot": lambda: get_onehot_preprocessor(scale=True),
	"onehot": lambda: get_onehot_preprocessor(scale=False),
	"catboost": get_catboost_preprocessor,
}


def get_preprocessor(model_name, config):
	"""Выбирает обработку по конфигу. Стратегия none оставляет данные как есть"""
	strategy = config["preprocessing"][model_name]
	if strategy == "none":
		return Pipeline([("preprocessing", "passthrough")])

	return Pipeline([
		("feature_engineering", HousePricesTransformer()),
		("preprocessing", PREPROCESSORS[strategy]()),
	])
