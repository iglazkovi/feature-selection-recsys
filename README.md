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

Требуется Python 3.12. Выполняйте команды из корня репозитория.

```bash
python -m pip install -r requirements.txt
```

## Данные

Датасеты не входят в репозиторий. Команда `prepare_data.py` скачивает датасет в `data/<имя>` и подготавливает его. Если загрузка прервалась, запустите команду ещё раз: уже скачанные файлы будут использованы повторно. Частично скачанный файл догружается, если сервер поддерживает докачку.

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
| `amazon_video_games` | [Amazon Reviews 2023, 5-core](https://amazon-reviews-2023.github.io/data_processing/5core.html#before-data-splitting), категория Video_Games |
| `amazon_beauty` | [Amazon Reviews 2023, 5-core](https://amazon-reviews-2023.github.io/data_processing/5core.html#before-data-splitting), категория All_Beauty |
| `amazon_video_games_2018` | [Amazon Reviews 2018](https://nijianmo.github.io/amazon/), Video Games, 5-core |
| `amazon_beauty_2014` | [Amazon Reviews 2014](https://mcauleylab.ucsd.edu/public_datasets/data/amazon/links_local.html), Beauty, 5-core |
| `steam` | [Steam](https://mcauleylab.ucsd.edu/public_datasets/data/datasets.html#steam_data) |
| `beeradvocate` | [BeerAdvocate](https://mcauleylab.ucsd.edu/public_datasets/data/datasets.html#multi_aspect) |

`hm` скачивается вручную с Kaggle: перед запуском `prepare_data.py` положите `articles.csv` и `transactions_train.csv` в `data/hm/raw`.

### Прямые ссылки на файлы Amazon

У релизов 2014, 2018 и 2023 отдельные страницы описания. Все архивы, которые скачивает `prepare_data.py`, размещены на сервере [McAuley Lab](https://mcauleylab.ucsd.edu/public_datasets/data/). Для каждого датасета скрипт скачивает файл взаимодействий 5-core и отдельный архив метаданных категории. При подготовке используются метаданные товаров из файла взаимодействий.

| Имя | Взаимодействия 5-core | Метаданные |
|---|---|---|
| `amazon_video_games` (2023) | [Video_Games.csv.gz](https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/benchmark/5core/rating_only/Video_Games.csv.gz) | [meta_Video_Games.jsonl.gz](https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/meta_categories/meta_Video_Games.jsonl.gz) |
| `amazon_beauty` (2023) | [All_Beauty.csv.gz](https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/benchmark/5core/rating_only/All_Beauty.csv.gz) | [meta_All_Beauty.jsonl.gz](https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/meta_categories/meta_All_Beauty.jsonl.gz) |
| `amazon_video_games_2018` | [Video_Games_5.json.gz](https://mcauleylab.ucsd.edu/public_datasets/data/amazon_v2/categoryFilesSmall/Video_Games_5.json.gz) | [meta_Video_Games.json.gz](https://mcauleylab.ucsd.edu/public_datasets/data/amazon_v2/metaFiles2/meta_Video_Games.json.gz) |
| `amazon_beauty_2014` | [reviews_Beauty_5.json.gz](https://mcauleylab.ucsd.edu/public_datasets/data/amazon/categoryFiles/reviews_Beauty_5.json.gz) | [meta_Beauty.json.gz](https://mcauleylab.ucsd.edu/public_datasets/data/amazon/categoryFiles/meta_Beauty.json.gz) |

Для релиза 2023 используются файлы из раздела **Before Data Splitting**, чтобы разбиение выполнял сам проект. Архив рейтингов All Beauty 2023 сохраняется локально как `All_Beauty_5core.csv.gz`. У McAuley Lab `All_Beauty` и `Beauty_and_Personal_Care` — разные категории.

### Статистика датасетов

Подсчёт ведётся после фильтрации, до разбиения на окна. Взаимодействием считается уникальная пара «пользователь — объект».

| Датасет | Пользователи | Объекты | Взаимодействия | Плотность, % | На пользователя, среднее / медиана | На объект, среднее / медиана |
|---|---:|---:|---:|---:|---:|---:|
| `amazon_beauty` | 253 | 356 | 2 535 | 2.8145 | 10.02 / 7 | 7.12 / 7 |
| `amazon_video_games` | 94 762 | 25 612 | 814 586 | 0.0336 | 8.60 / 6 | 31.80 / 12 |
| `amazon_beauty_2014` | 22 363 | 12 101 | 198 502 | 0.0734 | 8.88 / 6 | 16.40 / 9 |
| `amazon_video_games_2018` | 55 223 | 17 408 | 473 427 | 0.0492 | 8.57 / 6 | 27.20 / 12 |
| `beeradvocate` | 33 388 | 66 055 | 1 571 808 | 0.0713 | 47.08 / 3 | 23.80 / 2 |
| `ebnerd` | 18 827 | 12 042 | 3 045 053 | 1.3431 | 161.74 / 86 | 252.87 / 3 |
| `goodreads_crime` | 597 008 | 218 025 | 12 523 933 | 0.0096 | 20.98 / 6 | 57.44 / 7 |
| `hm` | 1 012 760 | 72 581 | 13 534 063 | 0.0184 | 13.36 / 7 | 186.47 / 27 |
| `kion` | 762 727 | 13 851 | 3 721 317 | 0.0352 | 4.88 / 2 | 268.67 / 11 |
| `mind` | 94 057 | 52 884 | 2 356 550 | 0.0474 | 25.05 / 15 | 44.56 / 2 |
| `steam` | 281 645 | 15 051 | 3 493 355 | 0.0824 | 12.40 / 8 | 232.10 / 22 |

`5-core` относится к исходным взаимодействиям, а `min_feature_count` — к признакам в обучающей части каждого окна. Для Beauty 2023 к отбору допускается признак, который есть хотя бы у одного обучающего товара. Для остальных датасетов порог по умолчанию в их конфигах равен пяти. После ограничения по датам и фильтрации по тёплым пользователям у 5-core товара в тестовом окне может остаться меньше пяти взаимодействий.

## Запуск

Полный прогон всех моделей и селекторов на всех подготовленных датасетах с временным разбиением:

```bash
python scripts/run_full.py
```

Полный прогон берёт модели и селекторы из реестров проекта. По умолчанию используются `all_remaining`, доли 2%, 5%, 10%, 20% и 50%, бюджет подбора 5 и имя `full`. Флаги `--datasets`, `--percentiles`, `--n_trials`, `--time_split` и `--exp_name` переопределяют настройки. Флаг `--resume` пропускает весь запуск на датасете, если в каталоге уже есть `results.csv`.

Эксперимент на одном датасете с выбранными моделями и селекторами:

```bash
python scripts/coldstart.py --dataset amazon_video_games --models popular itemknn --selection all frequent popular --percentiles 0.1 0.5 --exp_name amazon_example
```

Сравнение ItemKNN и HybridSVD с историей объекта запускается из корня проекта. Для нового прогона задайте новое имя.

```bash
bash scripts/run_hybrid_comparison.sh beeradvocate beeradvocate_history_v2 9
```

Аргументы по порядку — датасет (по умолчанию `amazon_beauty`), имя эксперимента (по умолчанию `itemknn_hybridsvd_full_<dataset>_v1`) и бюджет подбора (по умолчанию 9). Скрипт запускает 10 селекторов на долях 1%, 5%, 10%, 20% и 30% со схемой `temporal / all_remaining`. И валидация, и тест оценивают шаги 0, 1, 2, 3 и 5. Лог сохраняется в `results/<exp_name>.log`.

Допустимые значения:

| Параметр | Значения |
|----------|----------|
| `--models` | `random`, `popular`, `itemknn`, `hybridsvd`, `rrr`, `rrr_ridge`, `canonical`, `canonical_bfgs` |
| `--selection` | `no`, `all`, `random`, `frequent`, `popular`, `mrbess`, `cover`, `canonical`, `canonical_bfgs`, `canonical_maxvol_als`, `canonical_maxvol_bfgs`, `canonical_maxvol_freq` |
| `--split` | `temporal`, `random` |
| `--time_split` | `all_remaining`, `next_one`, `fixed_holdout` |

`--percentiles 0.1 0.5` задаёт доли сохраняемых признаков (10% и 50%). `--steps` задаёт число уже известных пользователей нового объекта (по умолчанию от 0 до 5). `all_remaining` считает целевыми всех оставшихся пользователей объекта, `next_one` — только следующего, а `fixed_holdout` — последние взаимодействия (до трёх по умолчанию). Объект участвует на тех шагах, на которых схема может сформировать цели.

Флаг `--use_item_history` включает использование известных взаимодействий нового объекта для ItemKNN и HybridSVD при `k > 0`. ItemKNN смешивает контентное сходство и сходство по известным пользователям. HybridSVD заново строит факторизацию для шага, добавляя к обучающим данным новые объекты и только их раскрытые взаимодействия. Селектор использует обучающую часть соответствующего этапа окна. Уже известные пользователи исключаются из выдачи при любом режиме истории.

`--n_trials` задаёт бюджет подбора гиперпараметров на валидации. Для ItemKNN по каждому рассмотренному набору прочих параметров перебираются все настроенные числа соседей и веса истории. Для фиксированного веса есть `--itemknn_history_weight`, для сетки — `--itemknn_history_weights`. Если в сетке несколько весов, в каждом окне нужен хотя бы один доступный шаг валидации при `k > 0`. `--validation_steps` задаёт шаги, метрика по которым усредняется при подборе. По умолчанию используется только `k = 0`.

Все параметры выводит `python scripts/coldstart.py --help`. Значения по умолчанию находятся в `scripts/configs/experiments/coldstart.yaml`.

Тот же эксперимент можно запустить через Hydra. Параметр `-m` запускает все перечисленные комбинации:

```bash
python scripts/coldstart_hydra.py dataset=kion 'models=[popular,itemknn]'
python scripts/coldstart_hydra.py -m split=temporal,random time_split=all_remaining,next_one
```

## Результаты

Результаты сохраняются в `results/<exp_name>/<split>/<dataset>/<time_split>/`. `exp_name` — имя эксперимента, которое задаётся флагом `--exp_name`. Запуски с одним именем на разных датасетах попадают в одну папку.

После записи CSV эксперимент автоматически сохраняет по одному графику для каждой модели в каталоге `plots/` внутри запуска. Автоматическая отрисовка использует `--target_metric` и `--topn` (по умолчанию NDCG@10). Для повторного построения передайте каталог эксперимента. Перестроенные графики сохраняются в `results/<exp_name>/plots/`.

```bash
python scripts/plot_results.py results/amazon_example --model itemknn --metric HR@10
```

Для `--metric` доступны HR@10, Recall@10, Precision@10, MRR@10, NDCG@10 и COV@10. Суффикс должен совпадать с `--topn` исходного запуска. `--percentile` задаёт долю для левого графика, `--step` — шаг для центрального. При 10% и `k = 0` используйте `--percentile 0.1 --step 0`. Можно также задать `--selection`, `--split` и `--time_split`. Для `no` и `all` отрисовка использует сохранённые значения для каждой доли.

Эксперимент автоматически записывает `selection_overlap.csv` и `selection_stability.csv`. Столбец `model` разделяет результаты моделей. Сводки качества создаются отдельной командой `aggregate_results.py`. Обе команды ниже принимают каталог запуска конкретного датасета.

```bash
python scripts/aggregate_results.py results/amazon_example/temporal/amazon_video_games/all_remaining
python scripts/analyze_selected_features.py results/amazon_example/temporal/amazon_video_games/all_remaining
```

| Файл | Содержимое |
|------|------------|
| `results.csv` | Тестовые метрики по окнам, моделям, селекторам, долям признаков, шагам и группам оценки. |
| `trials.csv` | Проверенные конфигурации и их оценка на валидации. |
| `dataset_stats.csv` | Одна строка на запуск с размерами, плотностью и средними/медианами числа взаимодействий. |
| `selection_stats.csv` | Характеристики выбранных признаков по окну, бюджету, селектору и модели. Включает данные для третьей колонки, распределение частоты признаков, поддержку взаимодействиями и время отбора (`selection_seconds`). |
| `selections.jsonl` | Индексы и имена выбранных признаков, параметры и время отбора. |
| `config.yaml` | Параметры запуска, датасета и последовательной оценки. |
| `selection_diagnostics.csv`, `selection_iterations.csv` | Диагностика селекторов и история итераций при наличии соответствующих данных. |
| `feature_shift.csv` | Характеристики окна до отбора, доли новых объектов и пользователей, пересечение признаков и сдвиг распределения. |
| `summary.csv` | Среднее по окнам с данными, минимум, максимум и половина ширины доверительного интервала (`_ci`, по умолчанию 95%). При одном значении ширина записывается как 0. |
| `summary_user_groups.csv` | Сводка по группам пользователей. |
| `selection_stability.csv` | Среднее и минимальное сходство Жаккара наборов по парам окон для каждой модели, доли и селектора. |
| `selection_overlap.csv` | Попарное сравнение селекторов с одинаковым ненулевым числом признаков внутри одной модели, доли и окна. `intersection` — число общих признаков, `jaccard` — доля общих признаков в объединении, `left_seconds` и `right_seconds` — время каждого селектора. |

Время отбора измеряется в секундах внутри вызова селектора. При попадании в кэш сохраняется время исходного расчёта. Время подбора, обучения рекомендателя и построения графика в этом столбце не учитывается.

`scope` задаёт множество, по которому агрегируется качество. `overall` включает все объекты с целями на данном шаге, `metadata_available` — объекты хотя бы с одним выбранным признаком, `pure_cold` — объекты с пустым описанием после отбора. Остальные значения `scope` относятся к группам пользователей.

Для каждого окна популярность объекта рассчитывается как число уникальных пользователей, взаимодействовавших с ним в обучающей выборке. Для каждого пользователя оценочной выборки берётся средняя популярность понравившихся ему обучающих объектов. В Amazon, Goodreads и BeerAdvocate положительной считается оценка ≥ 4, в Steam — положительный отзыв. Для данных с неявной обратной связью используется взаимодействие, сохранённое загрузчиком. Пользователи с положительной историей сортируются по среднему, при равенстве — по внутреннему ID, и делятся на три примерно равные части: `niche`, `median` и `popular`.

HR, Recall, Precision, MRR и NDCG для группы учитывают позиции общего топа и усредняются по объектам с целевыми пользователями этой группы. COV показывает долю пользователей группы, попавших в топ хотя бы одного оцениваемого объекта.

### Как читать график

Каждый график относится к одной модели и одному датасету. Слева показана метрика по числу известных пользователей `k` при фиксированной доле признаков, в центре — по доле признаков при фиксированном `k`. Справа приведена статистика наборов признаков для доли из левого графика. Одна строка панелей соответствует одному окну. Минимум и максимум по окнам доступны в сводных CSV.

В шапке приведены характеристики всего подготовленного датасета до разбиения. Users, items и interactions — числа пользователей, объектов и уникальных пар пользователь–объект. Density — плотность матрицы взаимодействий $A$.Interactions per user / per item — среднее и медиана количества взаимодействий на пользователя или объект соответственно.

Таблица справа описывает тестовый этап окна. Input features*— размер словаря после порога частоты на обучающих объектах, до отбора селектором. Процент в заголовке задаёт бюджет отбора. Бейзлайны `no` и `all` сохраняют соответственно ноль или все входные признаки.

| Поле | Как считается |
|---|---|
| Selector | Метод отбора для указанной модели. |
| Kept | Фактическое число выбранных признаков. |
| Density | Плотность матрицы признаков $F$ после отбора. |
| Feat/item | Среднее число выбранных признаков на обучающий объект, включая объекты с нулём признаков. |
| Coverage | Доля тестовых объектов после фильтра по тёплым пользователям, у которых есть хотя бы один выбранный признак. Для таблицы берётся весь такой набор объектов окна, без ограничения по шагу `k`. |

New items — доля объектов, которые впервые встретились в тестовой выборке.

New users — доля пользователей, которые впервые встретились в тестовой выборках.

Оба показателя рассчитываются до того, как в тестовой выборке оставляют только теплых пользователей.

Train/test overlap — доля уникальных признаков тестовых объектов, которые встречаются и у обучающих объектов. Для расчёта берут исходные признаки, до фильтрации по частоте и отбора селектором.

Сдвиг признаков можно рассчитать отдельно по подготовленному датасету:

```bash
python scripts/analyze_feature_shift.py --dataset amazon_video_games
```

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
