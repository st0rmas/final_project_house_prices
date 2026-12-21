# House Prices

Модели для [соревнования House Prices на Kaggle](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques) предсказывают цену продажи дома. Проект сравнивает классические алгоритмы, нейросеть и стекинг.

## Быстрый запуск

Команды для macOS и Linux выполняются из корня проекта с Python 3.12.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Для первой загрузки с Kaggle примите [правила соревнования](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/rules) и сохраните [API-токен](https://www.kaggle.com/settings/api) в файле `~/.kaggle/access_token` или в переменной окружения `KAGGLE_API_TOKEN`.

Если у вас уже есть [архив](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data), замените первую команду ниже на `python download_data.py --archive house-prices-advanced-regression-techniques.zip`. Если `train.csv` и `test.csv` уже лежат в `data/`, сразу запустите обучение.

```bash
python download_data.py
python main.py
```

По умолчанию обучается полносвязная нейросеть на пяти фолдах. Предсказания и метрики сохраняются в `results/`. При настроенном доступе к Kaggle достаточно запустить `python main.py` — скрипт сам загрузит недостающие CSV.

#### Обучение

Каждая команда обучает модель и формирует предсказания для тестовой выборки.

| Команда | Модель |
| --- | --- |
| `python main.py` | Модель из `config.yaml` (по умолчанию MLP) |
| `python main.py --model linreg` | Линейная регрессия |
| `python main.py --model ridge` | Ridge |
| `python main.py --model lasso` | Lasso |
| `python main.py --model elastic_net` | ElasticNet |
| `python main.py --model knn` | Метод ближайших соседей |
| `python main.py --model decision_tree` | Дерево решений |
| `python main.py --model random_forest` | Случайный лес |
| `python main.py --model catboost` | CatBoost |
| `python main.py --model lightgbm` | LightGBM |
| `python main.py --model xgboost` | XGBoost |
| `python main.py --model mlp` | Нейросеть на PyTorch |
| `python main.py --stacking` | Стекинг с метамоделью из `stacking.meta_model` |

Параметры находятся в [config.yaml](config.yaml). По умолчанию данные разбиваются на пять фолдов. Прогнозы фолдов усредняются в логарифмической шкале, затем переводятся в доллары. Для одного разбиения задайте `validation.use_cv: false` и `ensemble.active: false`. Для стекинга оставьте кросс-валидацию включённой.

#### Результаты

Для отправки на Kaggle выберите файл `results/tracking/<запуск>/submission_<запуск>.csv` со столбцами `Id` и `SalePrice`. Точный путь выводится в конце запуска.

- `results/metrics.csv` — история запусков и метрики валидации. Для стекинга сохраняются только сведения о запуске.
- `results/tracking/<запуск>/experiment.yaml` — параметры модели и метрики запуска.
- `results/plots/` — графики функции потерь и RMSE для MLP.
- `logs/` — логи запусков. Для подробностей по эпохам укажите `logging.level: DEBUG`.

---

### Идеи, что сделать

1. Добавить таблицу сравнения моделей в README [done]
2. Сохранять параметры и метрики каждого эксперимента [done]
3. При обучении MLP на всей выборке брать медиану лучших эпох по фолдам [не сделал]

---

### Заметки

- Модели предсказывают `log1p(SalePrice)`. Для сабмита цена восстанавливается через `expm1`.
- В стекинге метамодель ElasticNet обучается на прогнозах ElasticNet, CatBoost и MLP для валидационных фолдов. Отдельная CV для метамодели не рассчитывается.

### Результаты

CV — среднее RMSE по пяти фолдам для `log1p(SalePrice)`, CV STD — стандартное отклонение RMSE между фолдами, LB — результат на публичном лидерборде Kaggle. Чем меньше CV и LB, тем лучше.

| Approach                       | CV     | CV STD | LB      | Date        |
| ------------------------------ | ------ | ------ | ------- | ----------- |
| LinReg + minimal preprocessing | 0.1422 | 0.0429 | 0.14668 | 16.12 16:30 |
| ElasticNet [1]                 | 0.1348 | 0.0443 | 0.13381 | 16.12 17:25 |
| KNN                            | 0.1734 | 0.0128 | -       | 16.12 22:20 |
| Decision Tree                  | -      | -      | 0.19081 | 16.12 22:40 |
| Random Forest                  | 0.1363 | 0.0164 | 0.14102 | 16.12 23:45 |
| CatBoost                       | 0.1249 | 0.0137 | 0.12556 | 17.12 13:00 |
| XGBoost                        | -      | -      | 0.12878 | 17.12 13:31 |
| LightGBM                       | 0.1270 | 0.0178 | 0.12849 | 17.12 15:00 |
| MLP baseline [2]               | 0.1636 | -      | 0.15770 | 17.12 22:50 |
| MLP (128, 64) [3]              | 0.1249 | 0.0203 | 0.12328 | 18.12 19:03 |
| MLP full                       | 0.1254 | 0.0199 | 0.12412 | 20.12 22:14 |
| MLP + feature engineering      | 0.1208 | 0.0171 | 0.12431 | 20.12 23:30 |
| Stacking                       | -      | -      | 0.12243 | 21.12 02:01 |

### Аннотации

| № | Annotation |
| --- | --- |
| 1 | Среди линейных моделей лучший результат показал ElasticNet. В эксперименте с Lasso обнулились 158 из 258 коэффициентов. |
| 2 | Базовая MLP со скрытыми слоями 32 и 16, без BatchNorm и Dropout. |
| 3 | MLP со скрытыми слоями 128 и 64, без BatchNorm, с Dropout 0.2, Tanh и Adam (`lr=0.0001`, `weight_decay=0.001`). |

### Лучшая модель

Лучший результат по CV показала MLP с дополнительными признаками, на публичном лидерборде — стекинг.

| Model                     | CV     | Public LB | Private LB |
| ------------------------- | ------ | --------- | ---------- |
| MLP + feature engineering | 0.1208 | 0.12431   | -          |
| Stacking                  | -      | 0.12243   | -          |
