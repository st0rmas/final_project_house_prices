import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

from preprocessing import features as f


# Словарь вида:
# Ключ: Тип объекта - Значения: [Признаки, которые характеризуют наличие объекта; Доп признаки объекта]
GROUPS = {
    "Garage": (
        ["GarageArea", "GarageCars"],
        ["GarageType", "GarageFinish", "GarageQual", "GarageCond", "GarageYrBlt"],
    ),
    "Basement": (
        ["TotalBsmtSF", "BsmtFinSF1", "BsmtFinSF2", "BsmtUnfSF",
         "BsmtFullBath", "BsmtHalfBath"],
        ["BsmtQual", "BsmtCond", "BsmtExposure", "BsmtFinType1", "BsmtFinType2"],
    ),
    "Fireplace": (["Fireplaces"], ["FireplaceQu"]),
    "Pool": (["PoolArea"], ["PoolQC"]),
    "MasVnr": (["MasVnrArea"], ["MasVnrType"]),
    "MiscFeature": (["MiscVal"], ["MiscFeature"]),
}

# Используем исходные признаки до отбрасывания DROP_FEATURES
NUMERIC = f.RAW_NUMERICAL_FEATURES
TEXT_FEATURES = f.RAW_CATEGORICAL_FEATURES + f.RAW_ORDINAL_FEATURES


def _mode(series, default):
    values = series.mode()
    return values.iloc[0] if not values.empty else default


class HousePricesTransformer(TransformerMixin, BaseEstimator):
    """Вычисляет статистики только на обучающей части фолда"""

    def __init__(self, min_group_size=5):
        self.min_group_size = min_group_size

    @staticmethod
    def _prepare(X):
        data = X.loc[:, f.RAW_FEATURES].copy()

        for col in TEXT_FEATURES:
            data[col] = data[col].astype("string").str.strip().replace(
                ["", "NA", "None"], pd.NA
            )

        for col in NUMERIC:
            data[col] = data[col].astype(float)

        for name in ("Alley", "Fence"):
            data["Has" + name] = data[name].notna().astype("int8")
            data[name] = data[name].fillna("No" + name)

        for name, (sizes, details) in GROUPS.items():
            present = data[sizes].gt(0).any(axis=1) | data[details].notna().any(axis=1)

            # Первый столбец содержит основную площадь или количество, по которым определяем
            # существует ли объект
            absent = data[sizes[0]].eq(0)

            if name == "Garage":
                absent |= data["GarageCars"].eq(0)

            if name == "MiscFeature":
                absent |= data["MiscFeature"].isna()

            flag = "Has" + name
            data[flag] = np.select([present, absent], [1, 0], default=-1).astype("int8")

            no_object = data[flag].eq(0)

            for col in sizes:
                data.loc[no_object, col] = 0

            for col in details:
                if col != "GarageYrBlt":
                    data.loc[no_object, col] = "No" + name
                    data.loc[data[flag].eq(-1), col] = "Unknown"

        return data

    def fit(self, X, y=None):
        data = self._prepare(X)

        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = len(X.columns)

        valid = data["LotFrontage"].gt(0) & data["LotArea"].gt(0)
        lots = data.loc[valid]

        ratio = lots["LotFrontage"] / np.sqrt(lots["LotArea"])
        groups = ratio.groupby([lots["Neighborhood"], lots["LotShape"]])

        self.frontage_ratio_ = groups.median()[groups.size() >= self.min_group_size]
        self.frontage_by_area_ = lots.groupby("Neighborhood")["LotFrontage"].median()

        # Рассчитываем медианную жилую площадь домов для каждого района.
        # Используем для определения относительной площади дома в своем районе.
        # Для неизвестных районов сохраняем общую медиану по обучающей выборке.
        homes = data.loc[data["GrLivArea"].gt(0)]

        self.living_area_by_neighborhood_ = (
            homes.groupby("Neighborhood")["GrLivArea"].median()
        )

        self.living_area_median_ = homes["GrLivArea"].median()

        # Рассчитываем статистики для заполнения пропусков.
        # Для каждой группы выбираем дома, у которых соответствующий объект существует.
        # Для числовых признаков сохраняем медиану, для категориальных — моду.
        # Если статистику определить невозможно, используем дефолтные значения

        self.fill_values_ = {}

        for name, (sizes, details) in GROUPS.items():
            subset = data.loc[data["Has" + name].eq(1)]

            for col in sizes + details:
                if col in NUMERIC:
                    values = subset[col].dropna()
                    fallback = data[col].dropna()

                    if values.empty:
                        values = fallback

                    self.fill_values_[col] = values.median() if len(values) else 0.0
                else:
                    self.fill_values_[col] = _mode(subset[col], "Unknown")

        for col in NUMERIC:
            if col not in self.fill_values_:
                values = data[col].dropna()
                self.fill_values_[col] = values.median() if len(values) else 0.0

        for col in TEXT_FEATURES:
            if col not in self.fill_values_:
                self.fill_values_[col] = _mode(data[col], "Missing")

        self.fill_values_["MSSubClass"] = _mode(data["MSSubClass"], -1)

        return self

    def _add_features(self, data):
        """Создаёт новые признаки на основе уже обработанных данных."""

        # Безопасное деление. Если знаменатель равен 0 или отсутствует,
        # возвращаем значение по умолчанию.
        def divide(numerator, denominator, default=0.0):
            return numerator.div(
                denominator.where(denominator > 0)
            ).fillna(default)

        # Возраст дома на момент продажи
        data["HouseAge"] = (
            data["YrSold"] - data["YearBuilt"]
        ).clip(lower=0)

        # Возраст гаража на момент продажи.
        # Если гаража нет или его наличие неизвестно, устанавливаем 0
        garage_age = (
            data["YrSold"] - data["GarageYrBlt"]
        ).clip(lower=0)

        data["GarageAge"] = garage_age.where(
            data["HasGarage"].eq(1), 0
        )

        # Количество лет с момента последней реконструкции
        data["YearsSinceRemodel"] = (
            data["YrSold"] - data["YearRemodAdd"]
        ).clip(lower=0)

        # Проводилась ли реконструкция дома
        data["IsRemodeled"] = (
            data["YearRemodAdd"] > data["YearBuilt"]
        ).astype("int8")

        # Общая площадь дома с учетом этажей и подвала
        data["TotalSF"] = (
            data["TotalBsmtSF"]
            + data["1stFlrSF"]
            + data["2ndFlrSF"]
        )

        # Общее количество санузлов с учетом неполных
        data["TotalBathrooms"] = (
            data["FullBath"]
            + data["BsmtFullBath"]
            + 0.5 * (data["HalfBath"] + data["BsmtHalfBath"])
        )

        # Общая площадь веранд, террас и деревянного настила
        porch_cols = [
            "WoodDeckSF",
            "OpenPorchSF",
            "EnclosedPorch",
            "3SsnPorch",
            "ScreenPorch"
        ]

        data["TotalPorchSF"] = data[porch_cols].sum(axis=1)

        # Наличие второго этажа
        data["HasSecondFloor"] = (
            data["2ndFlrSF"] > 0
        ).astype("int8")

        # Средняя жилая площадь на одну комнату
        data["AvgRoomArea"] = divide(
            data["GrLivArea"],
            data["TotRmsAbvGrd"]
        )

        # Доля отделанной площади подвала
        data["FinishedBsmtRatio"] = divide(
            data["BsmtFinSF1"] + data["BsmtFinSF2"],
            data["TotalBsmtSF"]
        ).clip(0, 1)

        # Приблизительная доля свободной площади участка
        data["FreeLotRatio"] = divide(
            data["LotArea"] - data["1stFlrSF"],
            data["LotArea"]
        ).clip(0, 1)

        # Площадь гаража на одно машиноместо
        data["GarageAreaPerCar"] = divide(
            data["GarageArea"],
            data["GarageCars"]
        ).where(data["HasGarage"].eq(1), 0)

        # Взаимодействие признаков (Feature Interactions).
        # Позволяем модели учитывать зависимость влияния площади
        # на стоимость дома от его качества.
        data["QualityArea"] = (
            data["OverallQual"] * data["GrLivArea"]
        )

        # Взаимодействие возраста дома и его состояния
        data["AgeCondition"] = (
            data["HouseAge"] * data["OverallCond"]
        )

        # Относительная площадь дома в рамках своего района.
        # Для неизвестных районов используем общую медиану по трейну.
        typical_area = data["Neighborhood"].map(
            self.living_area_by_neighborhood_
        ).fillna(self.living_area_median_)

        data["RelativeLivingArea"] = divide(
            data["GrLivArea"],
            typical_area,
            default=1.0
        )

        return data

    def transform(self, X):
        check_is_fitted(self, "fill_values_")
        data = self._prepare(X)

        keys = pd.MultiIndex.from_frame(data[["Neighborhood", "LotShape"]])

        # Оцениваем отношение ширины участка к квадратному корню из его площади.
        # Рассчитываем медианный коэффициент для каждой комбинации района и формы участка.
        # Для малочисленных групп используем медиану ширины по району.
        ratio = self.frontage_ratio_.reindex(keys).to_numpy()
        area = data["LotArea"].where(data["LotArea"].gt(0))
        estimate = np.sqrt(area) * ratio

        data["LotFrontage"] = (
            data["LotFrontage"].fillna(estimate)
            .fillna(data["Neighborhood"].map(self.frontage_by_area_))
        )

        data = data.fillna(self.fill_values_)
        data["MSSubClass"] = data["MSSubClass"].astype(int)

        # Создаём новые признаки после заполнения всех пропусков
        data = self._add_features(data)

        return data.loc[:, f.FEATURES]

    def get_feature_names_out(self, input_features=None):
        return np.asarray(f.FEATURES, dtype=object)