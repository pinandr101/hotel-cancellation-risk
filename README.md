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

## Оценка и валидация модели

Из корня проекта, после установки зависимостей:

```bash
python -m src.validation.evaluate
python -m unittest discover -s tests -v
```

Используется уже сохранённая `models/model_v1.joblib`; не запускайте обучение
перед оценкой, если нужно повторить именно оценку версии v1. Контрольная сумма
исходной части сверяется с паспортом v1. Протокол `src/validation/protocol.json`
фиксирует критерии до теста; пороги риска подбираются по out-of-fold прогнозам
пяти временных фолдов, не по тесту. Сравниваемые кандидаты обучаются только
на исходном обучающем периоде. Бутстреп — 1000 парных повторов по датам заезда.

Результаты сохраняются в `reports/validation/`: `test_metrics.csv`,
`confidence_intervals.csv`, `bootstrap.csv`, `threshold_grid.csv`,
`thresholds.json`, `slices.csv`, `importance.csv`, `pdp.csv`, `local.json`,
`robustness.csv`, `batches.csv`, `quality.json`, `corrupted_demo.csv`, `corrupted_predictions.csv`, графики
в `figures/` и `model_card.json`. Последний содержит решение о приёмке и
параметры для главы 5. Ошибки структуры/периода блокируют порцию; некорректные
строки исключаются, неизвестные категории переводятся в Other. Целевая метка
проверяется отдельно от прогноза. Порог PSI 0,20; числовые интервалы построены
по квантилям обучающей части. Пример испорченного CSV не используется для
обучения. Для контрольного воспроизведения используйте зафиксированные версии
зависимостей; фактическая среда запуска отражена в паспорте.

По результатам валидации модель направлена на доработку. В демонстрационном режиме допускается
использование прогнозов версии v1 с предупреждением о выявленных ограничениях. Результаты оценки
служат основанием для дальнейшего переобучения модели.
## Интеграция

Из корня репозитория (Python 3.14.3 — целевое окружение; в приложенных
результатах проверено Python 3.13.5, pandas 2.2.3, sklearn 1.8.0):

```bash
pip install -r requirements.txt
python -m src.service.system process data/incoming/batch_01.csv
python -m src.service.system process data/incoming/batch_02.csv
python -m src.service.system process data/incoming/batch_03.csv
python -m src.service.system process data/incoming/batch_04.csv
python -m src.service.system process data/incoming/batch_05.csv
python -m src.service.system status
python -m uvicorn src.service.api:app --host 127.0.0.1 --port 8000
```

Панель FastAPI: http://127.0.0.1:8000/; Swagger UI: http://127.0.0.1:8000/docs.
`POST /predict`, `GET /kpi?hotel=City%20Hotel`, `GET /health`, `GET /high-risk.csv`.
Пример JSON и фактический ответ приведены в `reports/integration/demo.json`.

Для Streamlit и MLflow (дополнительные зависимости, запуск не проверялся в
изолированной среде):

```bash
pip install -r requirements-integration.txt
python -m streamlit run src/service/dashboard.py
python -m src.service.registry_mlflow
```

Последняя команда синхронизирует версии, параметры, метрики, происхождение и
алиас `champion` в MLflow; повторяется после обработки или отката. Рабочая
версия обслуживания определяется атомарным указателем в SQLite. При отсутствии
MLflow локальная система продолжает работать. Для отката:

```bash
python -m src.service.system rollback v1
python -m src.service.system rollback candidate_batch_04_ad043c01
```

Откат возможен только к зарегистрированной версии. Результаты ранее обработанных
порций остаются неизменными. ВНИМАНИЕ: ни одна версия не сертифицирована для
оперативных решений; идентификатор строки — технический, не идентификатор брони.

`HOTEL_STATE` задаёт отдельный каталог для экспериментов; по умолчанию
`data/processed/system`. Не удаляйте рабочий каталог для повторного запуска;
для чистого эксперимента укажите новый каталог. Новые имена CSV требуют
`--start YYYY-MM-DD --end YYYY-MM-DD` (конец исключается). Для пяти исходных
порций период задан заранее. Повторный SHA-256 не меняет прогнозы, только журнал.
Порция без меток прогнозируется, но не участвует в обучении и оценке; отдельный
импорт поздних меток в учебном сценарии не реализован. Метрики и PSI относятся
ко всей порции, фильтр отеля действует на KPI и списки. При первой размеченной
порции независимого контроля нет; затем кандидат обучается на начальном train и
строго более ранних порциях, сравнивается на текущей, замена действует со следующей.
Порог риска фиксирован по главе 4. PSI сравнивается с обучением активной версии.

Docker:

```bash
docker compose up --build -d
docker compose run --rm api python -m src.service.system process data/incoming/batch_01.csv
docker compose run --rm api python -m src.service.registry_mlflow
```

Повторите команду для остальных порций. API: порт 8000; Streamlit: 8501.
Автотесты: `python -m unittest discover -s tests -v`. Отчёт демонстрации:
`reports/integration/demo.json`, `batch_01.png` … `batch_05.png`, `tests.log`.

Проверка воспроизводимости после обработки всех пяти порций:
`python -m src.service.reproduce`. Скрипт повторяет полный сценарий в отдельном
временном каталоге, сравнивает упорядоченные прогнозы, число строк, версии и
активную модель с текущей витриной. Фактически полученный результат —
`reports/integration/reproducibility.json`.
