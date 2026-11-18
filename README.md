# Система анализа риска отмены бронирования в отеле

Курсовая работа по дисциплине «Технологии и инструментарий машинного обучения».
Данные: Hotel booking demand (Antonio, Almeida, Nunes, 2019) — 119 390 бронирований
двух отелей (курортного и городского) с июля 2015 по август 2017 года.

## Окружение

```
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Либо в контейнере: `docker build -t hotel-risk . && docker run --rm hotel-risk`.

## Данные

| Каталог | Содержимое |
|---|---|
| `data/raw/` | исходный файл `hotel_bookings.csv`, не изменяется |
| `data/initial/` | исходная часть (заезды до 31.10.2016, около 59 %) |
| `data/incoming/` | порции новых данных `batch_01.csv` … `batch_05.csv` (по два месяца заездов) |

## Запуск

```
python -m src.data.split_data      # разбиение данных на исходную часть и порции
python -m src.eda.eda              # разведочный анализ -> reports/
```

Параметры (граница исходной части, длина порции, seed) задаются в `params.yaml`.

## Обучение и сравнение моделей

Скрипты используют **только обучающий период** с заездами до 01.07.2016.
Отложенная тестовая выборка (июль–октябрь 2016 года) и `data/incoming/`
не используются для подбора модели и гиперпараметров.

```bash
python -m src.models.train        # CV, модели, графики, метаданные
python -m src.models.ablation     # вклад новых признаков, коэффициенты
python -m unittest discover -s tests -v
```

Обработка произвольного CSV без повторного обучения преобразований:

```bash
python -m src.features.prepare data/initial/initial.csv --output data/processed/example.npy
```

Входные признаки: исходные поля, доступные на момент оформления бронирования
(их историческая доступность не подтверждена для части полей), плюс производные
признаки по плану второй главы. Из модели исключены поля, связанные с
последующим исходом бронирования. Для временной кросс-валидации используются
пять фолдов с расширяющимся окном, разделённых по уникальным датам заезда.

| Путь | Содержимое |
|---|---|
| `src/features/features.py` | детерминированная очистка и инженерия признаков, sklearn Pipeline |
| `src/features/prepare.py` | применение сохранённого преобразователя к CSV |
| `src/models/train.py` | сравнение моделей, L1/L2, настройка, сохранение итога |
| `src/models/ablation.py` | отдельная оценка производных и исходных кандидатов |
| `reports/tables/experiments_folds.csv` | полные метрики по каждому фолду |
| `reports/tables/experiments_summary.csv` | средние и стандартные отклонения |
| `reports/tables/derived_features_ablation_summary.csv` | вклад инженерии признаков |
| `reports/figures/fig_*.png` | графики качества моделей |
| `models/model_v1.joblib` | итоговый Pipeline с обученной моделью |
| `models/preprocessor_v1.joblib` | сохранённый препроцессор отдельно |
| `models/model_v1.json` | версия, контрольная сумма данных, схема CV, параметры и версии ПО |
