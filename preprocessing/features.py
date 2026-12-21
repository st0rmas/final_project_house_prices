
# Признаки, исключенные из итогового набора для обучения модели
DROP_FEATURES = {
    # Почти константные признаки
    "Utilities",
    "Street",
    "Heating",

    # Информация о наличии уже сохранена в бинарных признаках
    "PoolQC",
    "PoolArea",
    "MiscFeature",
    "MiscVal",

    # Учитывается в TotalPorchSF
    "3SsnPorch",

    # Сильно коррелирующие признаки
    "GarageCond",
    "GarageAge",
    "HasSecondFloor",
}

PRESENCE_FEATURES = [
    "HasGarage", "HasBasement", "HasFireplace", "HasPool",
    "HasMasVnr", "HasAlley", "HasFence", "HasMiscFeature",
]

# Новые признаки, созданные в рамках Feature Engineering
ENGINEERED_FEATURES = [
    "HouseAge", "GarageAge", "YearsSinceRemodel", "IsRemodeled",
    "TotalSF", "TotalBathrooms", "TotalPorchSF", "AvgRoomArea",
    "FinishedBsmtRatio", "HasSecondFloor", "QualityArea", "FreeLotRatio",
    "GarageAreaPerCar", "AgeCondition", "RelativeLivingArea",
]

RAW_NUMERICAL_FEATURES = [
    "LotFrontage", "LotArea", "OverallQual", "OverallCond",
    "YearBuilt", "YearRemodAdd", "MasVnrArea",
    "BsmtFinSF1", "BsmtFinSF2", "BsmtUnfSF", "TotalBsmtSF",
    "1stFlrSF", "2ndFlrSF", "LowQualFinSF", "GrLivArea",
    "BsmtFullBath", "BsmtHalfBath", "FullBath", "HalfBath",
    "BedroomAbvGr", "KitchenAbvGr", "TotRmsAbvGrd", "Fireplaces",
    "GarageYrBlt", "GarageCars", "GarageArea", "WoodDeckSF",
    "OpenPorchSF", "EnclosedPorch", "3SsnPorch", "ScreenPorch",
    "PoolArea", "MiscVal", "MoSold", "YrSold",
]

# Числовые признаки с выраженной правосторонней асимметрией,
# для которых применяется логарифмическое преобразование
LOG_FEATURES = [
    "LotArea",
    "LotFrontage",
    "TotalSF",
    "1stFlrSF",
    "GrLivArea",
]

RAW_CATEGORICAL_FEATURES = [
    "MSZoning", "Street", "Alley", "LotShape", "LandContour",
    "Utilities", "LotConfig", "LandSlope", "Neighborhood", "Condition1",
    "BldgType", "HouseStyle", "RoofStyle", "Exterior1st", "Exterior2nd",
    "MasVnrType", "Foundation", "Heating", "CentralAir", "Electrical",
    "Functional", "GarageType", "PavedDrive", "Fence", "MiscFeature",
    "SaleType", "SaleCondition",
]

QUALITY_ORDER = ["Missing", "Po", "Fa", "TA", "Gd", "Ex"]
BASEMENT_FINISH_ORDER = ["NoBasement", "Unf", "LwQ", "Rec", "BLQ", "ALQ", "GLQ"]

RAW_ORDINAL_MAPPING = {
    "ExterQual": QUALITY_ORDER,
    "ExterCond": QUALITY_ORDER,
    "BsmtQual": ["NoBasement", *QUALITY_ORDER[1:]],
    "BsmtCond": ["NoBasement", *QUALITY_ORDER[1:]],
    "HeatingQC": QUALITY_ORDER,
    "KitchenQual": QUALITY_ORDER,
    "FireplaceQu": ["NoFireplace", *QUALITY_ORDER[1:]],
    "GarageQual": ["NoGarage", *QUALITY_ORDER[1:]],
    "GarageCond": ["NoGarage", *QUALITY_ORDER[1:]],
    "PoolQC": ["NoPool", *QUALITY_ORDER[1:]],
    "GarageFinish": ["NoGarage", "Unf", "RFn", "Fin"],
    "BsmtExposure": ["NoBasement", "No", "Mn", "Av", "Gd"],
    "BsmtFinType1": BASEMENT_FINISH_ORDER,
    "BsmtFinType2": BASEMENT_FINISH_ORDER,
}

RAW_ORDINAL_FEATURES = list(RAW_ORDINAL_MAPPING)

RAW_NUMERICAL_CATEGORICAL_FEATURES = ["MSSubClass"]  # Числовой код класса здания без естественного порядка.

# Все признаки до генерации новых
RAW_FEATURES = (
    RAW_NUMERICAL_FEATURES + RAW_CATEGORICAL_FEATURES
    + RAW_ORDINAL_FEATURES + RAW_NUMERICAL_CATEGORICAL_FEATURES
)

# Отбор признаков для передачи в модель.
# Исходные списки остаются неизменными для работы HousePricesTransformer.
NUMERICAL_FEATURES = [
    col
    for col in RAW_NUMERICAL_FEATURES + PRESENCE_FEATURES + ENGINEERED_FEATURES
    if col not in DROP_FEATURES
]

CATEGORICAL_FEATURES = [
    col
    for col in RAW_CATEGORICAL_FEATURES
    if col not in DROP_FEATURES
]

ORDINAL_MAPPING = {
    col: categories
    for col, categories in RAW_ORDINAL_MAPPING.items()
    if col not in DROP_FEATURES
}

ORDINAL_FEATURES = list(ORDINAL_MAPPING)

NUMERICAL_CATEGORICAL_FEATURES = [
    col
    for col in RAW_NUMERICAL_CATEGORICAL_FEATURES
    if col not in DROP_FEATURES
]

# Все признаки
FEATURES = (
    NUMERICAL_FEATURES + CATEGORICAL_FEATURES
    + ORDINAL_FEATURES + NUMERICAL_CATEGORICAL_FEATURES
)