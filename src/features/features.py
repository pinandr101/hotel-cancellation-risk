"""Общие детерминированные преобразования бронирований для обучения и прогноза.

Все статистики (медианы, шкалы, справочники OneHotEncoder) обучаются только
на тренировочных наблюдениях через sklearn Pipeline.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

LEAKAGE_COLUMNS = (
    "reservation_status", "reservation_status_date", "assigned_room_type",
    "booking_changes", "arrival_date_year", "is_canceled",
)
# Факторы, заявленные в плане второй главы; историческая доступность
# отдельных полей требует отдельной проверки перед внедрением (глава 4).
NUMERIC = [
    "lead_time", "stays_in_weekend_nights", "stays_in_week_nights",
    "adults", "children", "babies", "is_repeated_guest",
    "previous_cancellations", "previous_bookings_not_canceled",
    "total_of_special_requests", "total_nights", "total_guests",
    "has_children", "arrival_month", "arrival_weekday", "is_non_refund",
    "prev_cancel_ratio", "has_agent", "has_company",
]
CATEGORICAL = [
    "hotel", "meal", "market_segment", "distribution_channel",
    "reserved_room_type", "deposit_type", "customer_type", "lead_time_group",
]
OPTIONAL_NUMERIC = ["adr", "required_car_parking_spaces"]
OPTIONAL_CATEGORICAL = ["country"]
REQUIRED = [
    "hotel", "lead_time", "arrival_date_year", "arrival_date_month",
    "arrival_date_day_of_month", "stays_in_weekend_nights", "stays_in_week_nights",
    "adults", "children", "babies", "meal", "country", "market_segment",
    "distribution_channel", "is_repeated_guest", "previous_cancellations",
    "previous_bookings_not_canceled", "reserved_room_type", "deposit_type",
    "agent", "company", "customer_type", "adr", "required_car_parking_spaces",
    "total_of_special_requests",
]


def arrival_dates(df: pd.DataFrame) -> pd.Series:
    return pd.to_datetime(
        df["arrival_date_year"].astype(str) + "-"
        + df["arrival_date_month"].astype(str) + "-"
        + df["arrival_date_day_of_month"].astype(str),
        format="%Y-%B-%d", errors="coerce",
    )


def clean_data(df: pd.DataFrame, require_target: bool = False):
    """Статическая проверка/очистка DQ-03—DQ-09 без статистик иных выборок.

    Возвращает копию и счетчики отклонённых строк. Не удаляет полные дубликаты:
    их независимость не доказана, поэтому строковое исключение не обосновано.
    """
    absent = sorted(set(REQUIRED + (["is_canceled"] if require_target else [])) - set(df))
    if absent:
        raise ValueError(f"Отсутствуют обязательные поля: {absent}")
    out = df.copy()
    out["children"] = pd.to_numeric(out["children"], errors="coerce").fillna(0)
    out["country"] = out["country"].fillna("Unknown")
    out["meal"] = out["meal"].replace({"Undefined": "SC"})
    for c in ("market_segment", "distribution_channel"):
        out[c] = out[c].replace({"Undefined": "Other"}).fillna("Other")
    for c in ("hotel", "meal", "deposit_type", "customer_type", "reserved_room_type"):
        out[c] = out[c].fillna("Other")
    for c in ("lead_time", "adults", "babies", "adr", "stays_in_weekend_nights",
              "stays_in_week_nights", "required_car_parking_spaces"):
        out[c] = pd.to_numeric(out[c], errors="coerce")
    total_guests = out["adults"] + out["children"] + out["babies"]
    nights = out["stays_in_week_nights"] + out["stays_in_weekend_nights"]
    dates = arrival_dates(out)
    valid = (
        out["hotel"].isin(["City Hotel", "Resort Hotel"])
        & out["adults"].ge(0) & out["children"].between(0, 5)
        & out["babies"].between(0, 5) & total_guests.ge(1)
        & out["lead_time"].between(0, 800)
        & out["adr"].between(0, 1000)
        & nights.between(0, 60) & dates.notna()
    )
    if require_target:
        valid &= out["is_canceled"].isin([0, 1])
    info = {"rows_before": int(len(out)), "rows_excluded": int((~valid).sum()),
            "rows_after": int(valid.sum())}
    return out.loc[valid].copy(), info


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Только исходные поля, доступные без знания исхода бронирования."""
    out = df.drop(columns=list(LEAKAGE_COLUMNS), errors="ignore").copy()
    out["children"] = pd.to_numeric(out["children"], errors="coerce").fillna(0)
    out["country"] = out["country"].fillna("Unknown")
    out["meal"] = out["meal"].replace({"Undefined": "SC"})
    for c in ("market_segment", "distribution_channel"):
        out[c] = out[c].replace({"Undefined": "Other"}).fillna("Other")
    out["total_nights"] = out["stays_in_weekend_nights"] + out["stays_in_week_nights"]
    out["total_guests"] = out["adults"] + out["children"] + out["babies"]
    out["has_children"] = ((out["children"] + out["babies"]) > 0).astype(int)
    date = arrival_dates(df)
    out["arrival_month"] = date.dt.month
    out["arrival_weekday"] = date.dt.dayofweek
    out["lead_time_group"] = pd.cut(
        out["lead_time"], bins=[-1, 7, 30, 90, 180, 365, np.inf],
        labels=["0-7", "8-30", "31-90", "91-180", "181-365", ">365"],
    ).astype(str)
    out["is_non_refund"] = (out["deposit_type"] == "Non Refund").astype(int)
    prior = out["previous_cancellations"] + out["previous_bookings_not_canceled"]
    out["prev_cancel_ratio"] = np.divide(
        out["previous_cancellations"], prior,
        out=np.zeros(len(out), dtype=float), where=prior.to_numpy() > 0,
    )
    out["has_agent"] = out["agent"].notna().astype(int)
    out["has_company"] = out["company"].notna().astype(int)
    # planned_revenue является служебным показателем и НЕ входит в модель
    return out


DERIVED_NUMERIC = [
    "total_nights", "total_guests", "has_children", "arrival_month", "arrival_weekday",
    "is_non_refund", "prev_cancel_ratio", "has_agent", "has_company",
]
DERIVED_CATEGORICAL = ["lead_time_group"]


def make_preprocessor(extended: bool = True, dense: bool = False,
                      include_derived: bool = True) -> Pipeline:
    numerical = NUMERIC + (OPTIONAL_NUMERIC if extended else [])
    categorical = CATEGORICAL + (OPTIONAL_CATEGORICAL if extended else [])
    if not include_derived:
        numerical = [c for c in numerical if c not in DERIVED_NUMERIC]
        categorical = [c for c in categorical if c not in DERIVED_CATEGORICAL]
    numeric_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=80,
                                 max_categories=30, sparse_output=not dense)),
    ])
    transformer = ColumnTransformer(
        [("num", numeric_pipe, numerical), ("cat", cat_pipe, categorical)],
        remainder="drop", sparse_threshold=0.0 if dense else 1.0,
    )
    return Pipeline([
        ("features", FunctionTransformer(add_features, validate=False)),
        ("columns", transformer),
    ])


def make_pipeline(model, extended: bool = True, dense: bool = False,
                  include_derived: bool = True) -> Pipeline:
    return Pipeline([
        ("features", FunctionTransformer(add_features, validate=False)),
        ("columns", make_preprocessor(extended, dense, include_derived)["columns"]),
        ("model", model),
    ])


def load_ready_data(path: str | Path, require_target=False):
    """Обработать файл одной командой (без fit, без использования будущей разметки)."""
    df = pd.read_csv(path)
    return clean_data(df, require_target=require_target)
