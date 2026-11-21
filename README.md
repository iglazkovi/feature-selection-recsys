# Отбор признаков для рекомендательных систем

Пусть $A\in\mathbb{R}^{M\times N}$ - матрица взаимодействий пользователей
с объектами, а $F\in\mathbb{R}^{N\times K}$ - матрица признаков объектов.
У нового объекта взаимодействий ещё нет, поэтому его аудиторию приходится
предсказывать по контенту. Мы хотим выбрать $s$ признаков, достаточных
для такого предсказания.

## Команда

Илья Глазков, Артем Мингазов

## План работы

1. Подготовить сетап экспериментов, изучить, какие из датасетов наиболее подходят для сравнения.
2. Воспроизвести существующие методы отбора признаков и сравнить их с использованием всех признаков.
3. Разработать и проверить собственные методы с учётом поведения пользователей и зависимостей между признаками.
4. Сравнить точность предсказания аудитории, число признаков и время работы.

## Установка

Требуется Python 3.12.

```bash
pip install -r requirements.txt
```

## Данные

Датасеты не входят в репозиторий. Команда `prepare_data.py` скачивает датасет в `data/<имя>` и подготавливает его. Если загрузка прервалась, запустите команду ещё раз: она продолжится с места остановки.

Все датасеты, кроме `hm`:

```bash
python scripts/prepare_data.py all
```

Один датасет:

```bash
python scripts/prepare_data.py amazon_video_games
```

| Имя | Датасет |
|-----|---------|
| `ebnerd` | [EB-NeRD](https://recsys.eb.dk/dataset/), версия small |
| `mind` | [MIND](https://msnews.github.io/), версия small, копия [huyva/MIND-small](https://huggingface.co/datasets/huyva/MIND-small) |
| `goodreads_crime` | [Goodreads](https://mengtingwan.github.io/data/goodreads.html), раздел crime |
| `hm` | [H&M](https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations/data) |
| `kion` | [KION](https://github.com/irsafilo/KION_DATASET) |
| `amazon_video_games` | [Amazon Video Games](https://nijianmo.github.io/amazon/), версия 2018, 5-core |
| `steam` | [Steam](https://mcauleylab.ucsd.edu/public_datasets/data/datasets.html#steam_data) |
| `beeradvocate` | [BeerAdvocate](https://mcauleylab.ucsd.edu/public_datasets/data/datasets.html#multi_aspect) |

`hm` скачивается вручную с Kaggle: перед запуском `prepare_data.py` положите `articles.csv` и `transactions_train.csv` в `data/hm/raw`.

## Запуск

Полный прогон всех моделей и селекторов на всех подготовленных датасетах с временным разбиением:

```bash
python scripts/run_full.py
python scripts/plot_results.py results/full
```

Флаг `--resume` пропускает датасеты, для которых результаты уже есть. Флаги `--datasets`, `--percentiles`, `--n_trials`, `--time_split` и `--exp_name` меняют состав прогона.

Отдельный эксперимент:

```bash
python scripts/coldstart.py --dataset amazon_video_games --models popular itemknn --selection all frequent popular --percentiles 0.1 0.5
```

Допустимые значения:

| Параметр | Значения |
|----------|----------|
| `--models` | `random`, `popular`, `itemknn`, `hybridsvd`, `rrr`, `rrr_ridge`, `canonical`, `canonical_bfgs` |
| `--selection` | `no`, `all`, `random`, `frequent`, `popular`, `mrbess`, `cover`, `canonical`, `canonical_bfgs` |
| `--split` | `temporal`, `random` |
| `--time_split` | `all_remaining`, `next_one`, `fixed_holdout` |

Все параметры выводит `python scripts/coldstart.py --help`. Значения по умолчанию находятся в `scripts/configs/experiments/coldstart.yaml`.

Тот же эксперимент можно запустить через Hydra. Параметр `-m` запускает все перечисленные комбинации:

```bash
python scripts/coldstart_hydra.py dataset=kion 'models=[popular,itemknn]'
python scripts/coldstart_hydra.py -m split=temporal,random time_split=all_remaining,next_one
```

## Результаты

Результаты сохраняются в `results/<exp_name>/<split>/<dataset>/<time_split>/`. `exp_name` — имя эксперимента, которое задаётся флагом `--exp_name`. Запуски с одним именем на разных датасетах попадают в одну папку.

Построение графиков эксперимента:

```bash
python scripts/plot_results.py results/<exp_name>
```

Анализ одного запуска, сводная таблица сохраняется в `summary.csv`:

```bash
python scripts/aggregate_results.py <папка_результатов>
python scripts/analyze_selected_features.py <папка_результатов>
python scripts/analyze_feature_shift.py --dataset <имя>
```

| Файл | Содержимое |
|------|------------|
| `results.csv` | Тестовые метрики по окнам, моделям, селекторам, долям признаков, шагам и группам оценки. |
| `trials.csv` | Проверенные конфигурации и их оценка на валидации. |
| `selection_stats.csv` | Свойства выбранного набора. |
| `feature_shift.csv` | Сравнение признаков обучающих и новых объектов по окнам. |
| `summary.csv` | Среднее по окнам, половина ширины доверительного интервала (`_ci`), минимум и максимум. |
| `summary_user_groups.csv` | Сводка по группам пользователей. |
| `selection_stability.csv` | Сходство наборов одного селектора между окнами. |
| `selection_overlap.csv` | Попарное сравнение селекторов в одном окне при одинаковом ненулевом числе признаков. |

Для каждого окна популярность объекта рассчитывается как число уникальных пользователей, взаимодействовавших с ним в обучающей выборке. Для каждого пользователя оценочной выборки берётся средняя популярность понравившихся ему обучающих объектов. В Amazon, Goodreads и BeerAdvocate положительной считается оценка ≥ 4, в Steam — положительный отзыв. Для данных с неявной обратной связью используется взаимодействие, сохранённое загрузчиком. Пользователи с положительной историей сортируются по среднему, при равенстве — по внутреннему ID, и делятся на три примерно равные части: `niche`, `median` и `popular`.

HR, Recall, Precision, MRR и NDCG для группы учитывают позиции общего топа и усредняются по объектам с целевыми пользователями этой группы. COV показывает долю пользователей группы, попавших в топ хотя бы одного оцениваемого объекта.

Графики сохраняются в `results/<exp_name>/plots/` по одному PNG на датасет для выбранных модели и метрики. Слева показано качество по шагам, справа — по доле признаков. Каждому окну соответствует одна строка. Последние две строки показывают минимум и максимум по окнам для каждой точки. Параметры графика задаются флагами `--model`, `--metric`, `--step`, `--percentile`, `--split`, `--time_split`, `--scope` и `--selection`.

## Тесты

```bash
pytest
```

`tests/test_experiment.py` запускает эксперимент на подготовленных датасетах и пропускает остальные. Запуск только быстрых тестов:

```bash
pytest --ignore=tests/test_experiment.py
```

## Добавление селектора

1. Создайте подкласс `BaseFeatureSelector` из `source/selection/base.py` и реализуйте `select_features(interactions, features, data_description)`. Метод возвращает индексы выбранных признаков.
2. Добавьте класс в `get_selection_dict` в `scripts/coldstart.py`.
3. Добавьте гиперпараметры в `scripts/configs/selection/<имя>.yml`, если они есть. Их имена должны заканчиваться на `_fs`.
4. Добавьте тест в `tests/test_selection.py`.

## Добавление модели

1. Создайте подкласс `BaseRecommender` из `source/algo/coldstart/base.py` и реализуйте `build(interactions, features, data_description)` и `predict(features, data_description)`. Метод `predict` возвращает плотную матрицу размера объекты × пользователи.
2. Добавьте класс в `MODEL_SPECS` в `source/algo/coldstart/registry.py`.
3. Добавьте гиперпараметры в `scripts/configs/models/<имя>.yml`, если они есть.
