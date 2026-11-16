from pathlib import Path

import pandas as pd
import yaml


def load_params(path="params.yaml"):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def arrival_date(df):
    s = (df["arrival_date_year"].astype(str) + "-" + df["arrival_date_month"]
         + "-" + df["arrival_date_day_of_month"].astype(str))
    return pd.to_datetime(s, format="%Y-%B-%d")


def save(df, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, lineterminator="\n")


def main():
    p = load_params()
    raw = pd.read_csv(p["data"]["raw"])
    dates = arrival_date(raw)
    order = dates.sort_values(kind="stable").index
    raw, dates = raw.loc[order], dates.loc[order]

    start = pd.Timestamp(p["split"]["initial_end"])
    step = p["split"]["batch_months"]

    initial = raw[dates < start]
    save(initial, Path(p["data"]["initial"]))
    print(f"initial.csv: {len(initial)} записей")

    n = 1
    while start <= dates.max():
        end = start + pd.DateOffset(months=step)
        batch = raw[(dates >= start) & (dates < end)]
        path = Path(p["data"]["incoming_dir"]) / f"batch_{n:02d}.csv"
        save(batch, path)
        print(f"{path.name}: {len(batch)} записей, заезды "
              f"{start:%d.%m.%Y}-{end - pd.Timedelta(days=1):%d.%m.%Y}")
        start, n = end, n + 1


if __name__ == "__main__":
    main()
