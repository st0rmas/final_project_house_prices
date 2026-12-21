import numpy as np
import pandas as pd


def load_data(config):
	"""Получает обучающую и тестовую выборки"""
	train = pd.read_csv(config["data"]["train_path"])
	test = pd.read_csv(config["data"]["test_path"])
	target = config["data"]["target"]

	y = np.log1p(train[target])
	X = train.drop(columns=[target])

	return X, y, test


def remove_outliers(X, y):
	"""Исключает аномально дешёвые дома с большой жилой площадью, которые были изучены во время EDA"""

	outlier_mask = (
			(X["GrLivArea"] > 4000) &
			(y < np.log1p(300000))
	)

	return X.loc[~outlier_mask], y.loc[~outlier_mask]
