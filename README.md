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
