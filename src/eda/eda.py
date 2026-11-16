from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter, ScalarFormatter
from scipy import stats

from src.data.split_data import arrival_date, load_params

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
    "font.size": 11, "axes.titlesize": 12, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": "#e3e3e3",
    "axes.axisbelow": True, "figure.dpi": 150, "savefig.bbox": "tight",
})
BLUE, ORANGE, GRAY = "#2a78d6", "#eb6834", "#8a8a8a"
LABELS = {0: "Не отменено", 1: "Отменено"}

p = load_params()
FIG = Path(p["eda"]["figures_dir"])
TAB = Path(p["eda"]["tables_dir"])
FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)


def pct(x):
    return f"{x * 100:.2f}".replace(".", ",") + " %"


def comma(v, _):
    return f"{v:g}".replace(".", ",")


def save_fig(fig, name):
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            if isinstance(axis.get_major_formatter(), ScalarFormatter):
                axis.set_major_formatter(FuncFormatter(comma))
    fig.savefig(FIG / name)
    plt.close(fig)


def rate_bars(ax, df, col, title, order=None, top=None):
    g = df.groupby(col, observed=True)["is_canceled"].agg(["size", "mean"])
    if order is not None:
        g = g.reindex(order)
    else:
        g = g.sort_values("size", ascending=False)
    if top:
        g = g.head(top)
    g = g[::-1]
    names = [str(i) for i in g.index]
    ax.barh(names, g["mean"] * 100, color=BLUE, height=0.6)
    ax.axvline(df["is_canceled"].mean() * 100, color=GRAY, ls="--", lw=1)
    for y, (r, n) in enumerate(zip(g["mean"], g["size"])):
        ax.text(r * 100 + 1.5, y, f"{pct(r)} (n={n})", va="center",
                fontsize=9, bbox=dict(facecolor="white", edgecolor="none",
                                      pad=0.5))
    ax.set_xlim(0, 125)
    ax.set_xticks(range(0, 101, 20))
    ax.set_xlabel("Доля отмен, %")
    ax.set_title(title)
    ax.grid(axis="y", visible=False)


def cramers_v(table):
    chi2 = stats.chi2_contingency(table)[0]
    return np.sqrt(chi2 / (table.values.sum() * (min(table.shape) - 1)))


def rate(mask):
    return df.loc[mask, "is_canceled"].mean()


df = pd.read_csv(p["data"]["initial"])
df["arrival_date"] = arrival_date(df)
df["total_nights"] = (df["stays_in_weekend_nights"]
                      + df["stays_in_week_nights"])
df["total_guests"] = df["adults"] + df["children"].fillna(0) + df["babies"]
canceled = df["is_canceled"] == 1
source_cols = df.columns[:32]

# 1. Структура набора
pd.DataFrame({
    "dtype": df[source_cols].dtypes.astype(str),
    "unique": df[source_cols].nunique(),
    "missing": df[source_cols].isna().sum(),
    "missing_pct": (df[source_cols].isna().mean() * 100).round(2),
}).to_csv(TAB / "structure.csv")
df.describe().T.round(2).to_csv(TAB / "numeric_describe.csv")

# 2. Целевая переменная
target = df.groupby("hotel")["is_canceled"].agg(["size", "sum", "mean"])
target.loc["Всего"] = [len(df), canceled.sum(), canceled.mean()]
target.round(4).to_csv(TAB / "target.csv")

fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
counts = df["is_canceled"].value_counts().sort_index()
axes[0].bar([LABELS[i] for i in counts.index], counts.values,
            color=[BLUE, ORANGE], width=0.55)
for i, v in enumerate(counts.values):
    axes[0].text(i, v + 600, f"{v} ({pct(v / len(df))})", ha="center",
                 fontsize=10)
axes[0].set_ylabel("Число бронирований")
axes[0].set_title("а) Распределение классов")
ct = pd.crosstab(df["hotel"], df["is_canceled"])
x = np.arange(len(ct))
axes[1].bar(x - 0.18, ct[0], 0.34, color=BLUE, label=LABELS[0])
axes[1].bar(x + 0.18, ct[1], 0.34, color=ORANGE, label=LABELS[1])
for i, h in enumerate(ct.index):
    share = ct.loc[h, 1] / ct.loc[h].sum()
    axes[1].text(i + 0.18, ct.loc[h, 1] + 600, pct(share), ha="center",
                 fontsize=10)
axes[1].set_xticks(x, ct.index)
axes[1].set_title("б) Классы по типу отеля")
axes[1].legend(frameon=False)
for ax in axes:
    ax.grid(axis="x", visible=False)
save_fig(fig, "fig_target.png")

# 3. Качество данных
no_guests = df["total_guests"] == 0
quality = pd.Series({
    "Записей": len(df),
    "Полных дубликатов": df[source_cols].duplicated().sum(),
    "Пропуски children": df["children"].isna().sum(),
    "Пропуски country": df["country"].isna().sum(),
    "Пропуски agent": df["agent"].isna().sum(),
    "Пропуски company": df["company"].isna().sum(),
    "Нет ни одного гостя": no_guests.sum(),
    "Нет взрослых при наличии детей":
        ((df["adults"] == 0) & ~no_guests).sum(),
    "Ноль ночей": (df["total_nights"] == 0).sum(),
    "adr = 0": (df["adr"] == 0).sum(),
    "adr < 0": (df["adr"] < 0).sum(),
    "adr > 1000": (df["adr"] > 1000).sum(),
    "children или babies >= 9":
        ((df["children"] >= 9) | (df["babies"] >= 9)).sum(),
    "meal = Undefined": (df["meal"] == "Undefined").sum(),
    "market_segment = Undefined": (df["market_segment"] == "Undefined").sum(),
    "distribution_channel = Undefined":
        (df["distribution_channel"] == "Undefined").sum(),
})
quality.to_csv(TAB / "quality.csv", header=["count"])

dup = df[df[source_cols].duplicated(keep=False)]
pd.Series({
    "rows_in_dup_groups": len(dup),
    "cancel_rate": dup["is_canceled"].mean(),
    "share_groups": (dup["market_segment"] == "Groups").mean(),
    "share_non_refund": (dup["deposit_type"] == "Non Refund").mean(),
    "share_agent": dup["agent"].notna().mean(),
}).round(4).to_csv(TAB / "duplicates.csv", header=["value"])

# 4. Распределения признаков и связь с целевой переменной
fig, axes = plt.subplots(2, 2, figsize=(10, 7))
hist_specs = [("lead_time", "а) Срок до заезда, дней", np.arange(0, 560, 20)),
              ("adr", "б) Средняя цена за ночь (adr)", np.arange(0, 410, 10))]
for ax, (col, title, bins) in zip(axes[0], hist_specs):
    for cls, color in [(0, BLUE), (1, ORANGE)]:
        v = df.loc[df["is_canceled"] == cls, col]
        ax.hist(v, bins=bins, weights=np.full(len(v), 100 / len(v)),
                histtype="step", lw=2, color=color, label=LABELS[cls])
    ax.set_title(title)
    ax.set_ylabel("Доля бронирований, %")
bar_specs = [("total_nights", "в) Число ночей", 14),
             ("total_guests", "г) Число гостей", 5)]
for ax, (col, title, top) in zip(axes[1], bar_specs):
    values = np.arange(0, top + 1)
    for shift, (cls, color) in zip([-0.2, 0.2], [(0, BLUE), (1, ORANGE)]):
        v = df.loc[df["is_canceled"] == cls, col].clip(upper=top)
        share = v.value_counts(normalize=True).reindex(values, fill_value=0)
        share = share * 100
        ax.bar(values + shift, share, 0.38, color=color, label=LABELS[cls])
    ax.set_xticks(values, [str(i) for i in values[:-1]] + [f"{top}+"])
    ax.set_title(title)
    ax.set_ylabel("Доля бронирований, %")
    ax.grid(axis="x", visible=False)
axes[0, 0].legend(frameon=False)
fig.tight_layout()
save_fig(fig, "fig_numeric.png")

lead_labels = ["0-7", "8-30", "31-90", "91-180", "181-365", "> 365"]
df["lead_group"] = pd.cut(df["lead_time"], [-1, 7, 30, 90, 180, 365, 1000],
                          labels=lead_labels)
lg = (df.groupby("lead_group", observed=True)["is_canceled"]
      .agg(["size", "mean"]))
lg.round(4).to_csv(TAB / "lead_groups.csv")
fig, ax = plt.subplots(figsize=(9, 3.6))
ax.bar(lg.index.astype(str), lg["mean"] * 100, color=BLUE, width=0.6)
for i, (r, n) in enumerate(zip(lg["mean"], lg["size"])):
    ax.text(i, r * 100 + 1.5, f"{pct(r)}\nn={n}", ha="center", fontsize=9)
ax.axhline(canceled.mean() * 100, color=GRAY, ls="--", lw=1)
ax.set_ylim(0, 85)
ax.set_xlabel("Срок от бронирования до заезда, дней")
ax.set_ylabel("Доля отмен, %")
ax.grid(axis="x", visible=False)
save_fig(fig, "fig_lead_rate.png")

fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
rate_bars(axes[0, 0], df, "deposit_type", "а) Тип депозита")
rate_bars(axes[0, 1], df, "market_segment", "б) Сегмент рынка", top=7)
rate_bars(axes[1, 0], df, "customer_type", "в) Тип клиента")
rate_bars(axes[1, 1], df, "distribution_channel", "г) Канал продаж", top=4)
fig.tight_layout()
save_fig(fig, "fig_categorical.png")

df["special_req"] = df["total_of_special_requests"].clip(upper=3).astype(str)
df["parking"] = df["required_car_parking_spaces"].clip(upper=1).astype(str)
df["prev_cancel"] = df["previous_cancellations"].clip(upper=2).astype(str)
df["repeated"] = df["is_repeated_guest"].map({0: "Новый гость",
                                              1: "Повторный гость"})
fig, axes = plt.subplots(2, 2, figsize=(11, 6.5))
rate_bars(axes[0, 0], df.replace({"special_req": {"3": "3+"}}), "special_req",
          "а) Число особых пожеланий", order=["0", "1", "2", "3+"])
rate_bars(axes[0, 1], df.replace({"parking": {"1": "1+"}}), "parking",
          "б) Запрошено парковочных мест", order=["0", "1+"])
rate_bars(axes[1, 0], df.replace({"prev_cancel": {"2": "2+"}}), "prev_cancel",
          "в) Отмен в прошлом", order=["0", "1", "2+"])
rate_bars(axes[1, 1], df, "repeated", "г) Повторный гость",
          order=["Новый гость", "Повторный гость"])
fig.tight_layout()
save_fig(fig, "fig_behavior.png")

fig, ax = plt.subplots(figsize=(9, 4))
rate_bars(ax, df, "country", "", top=10)
save_fig(fig, "fig_country.png")

monthly = (df.groupby([df["arrival_date"].dt.to_period("M"), "is_canceled"])
           .size().unstack(fill_value=0))
monthly.to_csv(TAB / "monthly.csv")
fig, axes = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True)
x = np.arange(len(monthly))
axes[0].bar(x, monthly[0], color=BLUE, label=LABELS[0], width=0.75)
axes[0].bar(x, monthly[1], bottom=monthly[0], color=ORANGE, label=LABELS[1],
            width=0.75)
axes[0].set_ylabel("Число бронирований")
axes[0].legend(frameon=False, ncol=2)
axes[0].grid(axis="x", visible=False)
axes[1].plot(x, monthly[1] / monthly.sum(axis=1) * 100, color=ORANGE, lw=2,
             marker="o", ms=5)
axes[1].axhline(canceled.mean() * 100, color=GRAY, ls="--", lw=1)
axes[1].set_ylabel("Доля отмен, %")
axes[1].set_xticks(x, [str(i) for i in monthly.index], rotation=45)
axes[1].set_xlabel("Месяц заезда")
fig.tight_layout()
save_fig(fig, "fig_monthly.png")

# 5. Взаимосвязи между признаками
corr_cols = ["is_canceled", "lead_time", "total_nights", "adults", "children",
             "babies", "is_repeated_guest", "previous_cancellations",
             "previous_bookings_not_canceled", "booking_changes",
             "days_in_waiting_list", "adr", "required_car_parking_spaces",
             "total_of_special_requests"]
corr = df[corr_cols].corr(method="spearman")
corr.round(3).to_csv(TAB / "corr_spearman.csv")
cmap = LinearSegmentedColormap.from_list("div", [BLUE, "#f2f2f2", ORANGE])
fig, ax = plt.subplots(figsize=(10, 8.5))
im = ax.imshow(corr, cmap=cmap, vmin=-1, vmax=1)
ax.set_xticks(range(len(corr_cols)), corr_cols, rotation=60, ha="right",
              fontsize=9)
ax.set_yticks(range(len(corr_cols)), corr_cols, fontsize=9)
for i in range(len(corr_cols)):
    for j in range(len(corr_cols)):
        ax.text(j, i, f"{corr.iloc[i, j]:.2f}".replace(".", ","),
                ha="center", va="center", fontsize=7.5)
ax.grid(False)
fig.colorbar(im, ax=ax, fraction=0.04)
save_fig(fig, "fig_corr.png")

cat_cols = ["hotel", "meal", "market_segment", "distribution_channel",
            "deposit_type", "customer_type", "reserved_room_type",
            "assigned_room_type", "country", "agent", "reservation_status"]
v_target = {c: cramers_v(pd.crosstab(df[c].fillna("NA"), df["is_canceled"]))
            for c in cat_cols}
pd.Series(v_target).sort_values(ascending=False).round(3).to_csv(
    TAB / "cramers_v.csv", header=["cramers_v"])
pairs = [("market_segment", "distribution_channel"),
         ("agent", "market_segment"),
         ("reserved_room_type", "assigned_room_type"),
         ("market_segment", "deposit_type")]
pd.Series({f"{a} / {b}": cramers_v(pd.crosstab(df[a].fillna("NA"), df[b]))
           for a, b in pairs}).round(3).to_csv(TAB / "cramers_v_pairs.csv",
                                               header=["cramers_v"])

# 6. Признаки, недоступные в момент прогноза
room_changed = df["assigned_room_type"] != df["reserved_room_type"]
checks = {
    "reservation_status = Canceled/No-Show":
        df["reservation_status"] != "Check-Out",
    "assigned_room_type != reserved_room_type": room_changed,
    "booking_changes > 0": df["booking_changes"] > 0,
    "required_car_parking_spaces > 0": df["required_car_parking_spaces"] > 0,
    "country = PRT": df["country"] == "PRT",
}
pd.DataFrame([{"group": name, "size": m.sum(), "rate_true": rate(m),
               "rate_false": rate(~m)} for name, m in checks.items()]
             ).round(4).to_csv(TAB / "leakage.csv", index=False)
status_date = pd.to_datetime(df["reservation_status_date"])
status_lag = (df["arrival_date"] - status_date).dt.days
status_lag[canceled].describe().round(1).to_csv(TAB / "cancel_lag.csv")

# 7. Проверка гипотез
hyp = []
lead_c = df.loc[canceled, "lead_time"]
lead_nc = df.loc[~canceled, "lead_time"]
u = stats.mannwhitneyu(lead_c, lead_nc, alternative="greater")
rho = stats.spearmanr(df["lead_time"], df["is_canceled"]).statistic
hyp.append(["H1", "срок до заезда у отменённых больше", "Манна — Уитни",
            u.statistic, u.pvalue,
            f"медианы {lead_c.median():.0f} и {lead_nc.median():.0f}, "
            f"rho={rho:.3f}"])

t = pd.crosstab(df["deposit_type"], df["is_canceled"])
chi2, pv = stats.chi2_contingency(t)[:2]
hyp.append(["H2", "тип депозита связан с отменой", "хи-квадрат", chi2, pv,
            f"V Крамера={cramers_v(t):.3f}"])

has_req = df["total_of_special_requests"] > 0
chi2, pv = stats.chi2_contingency(pd.crosstab(has_req, df["is_canceled"]))[:2]
hyp.append(["H3", "особые пожелания снижают долю отмен", "хи-квадрат",
            chi2, pv,
            f"{pct(rate(has_req))} против {pct(rate(~has_req))}"])

city = df["hotel"] == "City Hotel"
p1, p2, pp = rate(city), rate(~city), canceled.mean()
z = (p1 - p2) / np.sqrt(pp * (1 - pp) * (1 / city.sum() + 1 / (~city).sum()))
hyp.append(["H4", "City Hotel отменяется чаще Resort Hotel", "z-тест долей",
            z,
            stats.norm.sf(z), f"{pct(p1)} против {pct(p2)}"])

repeated = df["is_repeated_guest"] == 1
chi2, pv = stats.chi2_contingency(
    pd.crosstab(repeated, df["is_canceled"]))[:2]
hyp.append(["H5", "повторные гости отменяют реже", "хи-квадрат", chi2, pv,
            f"{pct(rate(repeated))} против {pct(rate(~repeated))}"])

hyp = pd.DataFrame(hyp, columns=["id", "hypothesis", "test", "statistic",
                                 "p_value", "effect"])
hyp.to_csv(TAB / "hypotheses.csv", index=False)
print(hyp.to_string(index=False))
print(quality.to_string())
