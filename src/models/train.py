"""Обучение и честное сравнение моделей только по временной CV.

Запуск из корня проекта: python -m src.models.train
Тестовые месяцы и порции data/incoming НЕ используются ни для подбора,
ни для выбора итоговой модели.
"""
from __future__ import annotations

import hashlib
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import sklearn
import yaml
from scipy import sparse
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, recall_score, roc_auc_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.naive_bayes import BernoulliNB
from sklearn.tree import DecisionTreeClassifier

from src.features.features import arrival_dates, load_ready_data, make_pipeline

SEED = 42
TRAIN_END = "2016-07-01"
C_VALS = (0.01, 0.1, 1.0)
FOLDS = 5


def sha256(path):
    hasher = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def date_folds(dates: pd.Series):
    # Фолды построены ПО УНИКАЛЬНЫМ ДАТАМ, не по строкам.
    unique = np.sort(dates.unique())
    cv = TimeSeriesSplit(n_splits=FOLDS)
    for first, second in cv.split(unique):
        tr = np.flatnonzero(dates.isin(unique[first]).to_numpy())
        va = np.flatnonzero(dates.isin(unique[second]).to_numpy())
        assert np.max(dates.iloc[tr]) < np.min(dates.iloc[va])
        yield tr, va


def experiment(name, model, df, y, folds, extended=True, dense=False):
    result = []
    for fold_id, (tr, va) in enumerate(folds, 1):
        pipe = make_pipeline(clone(model), extended=extended, dense=dense)
        start = time.perf_counter()
        pipe.fit(df.iloc[tr], y.iloc[tr])
        seconds = time.perf_counter() - start
        proba = pipe.predict_proba(df.iloc[va])[:, 1]
        preds = proba >= 0.5
        actual = y.iloc[va]
        result.append({"name": name, "fold": fold_id, "features": "extended" if extended else "base",
                       "n_train": len(tr), "n_val": len(va),
                       "roc_auc": roc_auc_score(actual, proba),
                       "pr_auc": average_precision_score(actual, proba),
                       "recall_at_05": recall_score(actual, preds, zero_division=0),
                       "f1_at_05": f1_score(actual, preds, zero_division=0),
                       "brier": brier_score_loss(actual, proba),
                       "fit_s": seconds})
    return result


def plot_regularization(summary, out):
    fig, ax = plt.subplots(figsize=(8, 4.7))
    ax2 = ax.twinx()
    for kind, marker in (("L1", "o"), ("L2", "s")):
        rows = summary[summary["name"].str.match("LR_" + kind + "_C")].copy()
        rows["c"] = rows["name"].str.split("_C").str[-1].astype(float)
        rows = rows.sort_values("c")
        ax.plot(rows["c"], rows["roc_auc_mean"], marker=marker, label=f"ROC-AUC {kind}")
        if "nonzero" in rows:
            ax2.plot(rows["c"], rows["nonzero"], linestyle="--", marker=marker,
                     label=f"Ненулевые коэффициенты {kind}")
    ax.set_xscale("log")
    ax.set_xlabel("C (обратная сила регуляризации)")
    ax.set_ylabel("Средний ROC-AUC (временная CV)")
    ax2.set_ylabel("Число ненулевых коэффициентов (обучающая часть)")
    ax.grid(alpha=.25)
    a, b = ax.get_legend_handles_labels()
    c, d = ax2.get_legend_handles_labels()
    ax.legend(a+c, b+d, loc="center right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def plot_depth(rows, out):
    t = pd.DataFrame(rows).sort_values("max_depth")
    fig, ax = plt.subplots(figsize=(7.7, 4.5))
    ax.plot(t["max_depth"], t["train_roc_auc"], marker="o", label="Обучающие данные")
    ax.plot(t["max_depth"], t["val_roc_auc"], marker="s", label="Временная валидация")
    ax.set_xlabel("Максимальная глубина дерева")
    ax.set_ylabel("ROC-AUC")
    ax.grid(alpha=.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def plot_comparison(summary, out):
    top = summary.sort_values("roc_auc_mean", ascending=True).tail(10)
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.barh(top["name"], top["roc_auc_mean"], xerr=top["roc_auc_std"], capsize=2)
    ax.set_xlim(.45, min(1, max(.8, top["roc_auc_mean"].max()+.06)))
    ax.set_xlabel("ROC-AUC (среднее ± стандартное отклонение по фолдам)")
    ax.grid(axis="x", alpha=.2)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def main():
    root = Path(__file__).resolve().parents[2]
    params = yaml.safe_load((root / "params.yaml").read_text(encoding="utf-8"))
    source = root / params["data"]["initial"]
    df, clean_info = load_ready_data(source, require_target=True)
    dates = arrival_dates(df)
    train_mask = dates < pd.Timestamp(TRAIN_END)
    train = df.loc[train_mask].copy().sort_values(
        ["arrival_date_year", "arrival_date_month", "arrival_date_day_of_month"],
        key=lambda c: c.map({m: i for i, m in enumerate(pd.date_range("2000-01-01",periods=12,freq="MS").strftime("%B"),1)}) if c.name == "arrival_date_month" else c,
        kind="stable",
    )
    # Дополнительно стабильная сортировка по полной дате заезда.
    train = train.assign(_date=arrival_dates(train)).sort_values("_date", kind="stable").drop(columns="_date")
    y = train["is_canceled"].astype(int)
    assert not (arrival_dates(train) >= pd.Timestamp(TRAIN_END)).any()
    assert ((dates >= pd.Timestamp(TRAIN_END)) & (dates < pd.Timestamp("2016-11-01"))).sum() > 0
    folds = list(date_folds(arrival_dates(train)))
    pfig = root / "reports/figures"
    ptables = root / "reports/tables"
    models = root / "models"
    for x in [pfig, ptables, models, root / "data/processed"]:
        x.mkdir(parents=True, exist_ok=True)
    fold_meta = []
    for i,(a,b) in enumerate(folds,1):
        fdates=arrival_dates(train)
        fold_meta.append({"fold": i,"train_start":str(fdates.iloc[a].min().date()),
                          "train_end":str(fdates.iloc[a].max().date()),
                          "val_start":str(fdates.iloc[b].min().date()),
                          "val_end":str(fdates.iloc[b].max().date()),
                          "train_rows":len(a), "val_rows":len(b),
                          "val_cancel_share":round(float(y.iloc[b].mean()), 6)})
    pd.DataFrame(fold_meta).to_csv(ptables/"cv_folds.csv",index=False, float_format="%.6f")

    registry = [
        ("Dummy_prior", DummyClassifier(strategy="prior"), True, False),
        ("Naive_Bayes", BernoulliNB(alpha=2.0), True, False),
        ("Tree_depth_5", DecisionTreeClassifier(max_depth=5, min_samples_leaf=50,random_state=SEED), True,False),
        ("Random_Forest", RandomForestClassifier(n_estimators=100, max_depth=12,
                                                  min_samples_leaf=25, random_state=SEED,n_jobs=-1), True,False),
        ("Hist_Boost", HistGradientBoostingClassifier(max_iter=80, max_leaf_nodes=15,
                                                       learning_rate=.08, min_samples_leaf=45,
                                                       random_state=SEED), True, True),
    ]
    for kind in ("L1", "L2"):
        for c in C_VALS:
            registry.append((f"LR_{kind}_C{c:g}", LogisticRegression(
                l1_ratio=1.0 if kind=="L1" else 0.0, C=c, solver="liblinear" if kind=="L1" else "lbfgs",
                max_iter=1000, random_state=SEED),True,False))
    registry.append(("LR_L2_base_features", LogisticRegression(C=1, max_iter=1000,random_state=SEED),False,False))
    registry.append(("Hist_Boost_base_features",HistGradientBoostingClassifier(
        max_iter=80,max_leaf_nodes=15,learning_rate=.08,min_samples_leaf=45,
        random_state=SEED),False,True))

    records=[]
    for i,(name,model,extended,dense) in enumerate(registry,1):
        print(f"[{i}/{len(registry)}] {name}",flush=True)
        records.extend(experiment(name,model,train,y,folds,extended=extended,dense=dense))
        pd.DataFrame(records).to_csv(ptables/"experiments_folds.csv",index=False,float_format="%.6f")
    detail = pd.DataFrame(records)
    summary = detail.groupby("name",sort=False).agg(
        roc_auc_mean=("roc_auc","mean"),roc_auc_std=("roc_auc","std"),
        pr_auc_mean=("pr_auc","mean"), recall_mean=("recall_at_05","mean"),
        f1_mean=("f1_at_05","mean"),brier_mean=("brier","mean"),
        fit_s_mean=("fit_s","mean"),folds=("fold","count"),
    ).reset_index()
    nz=[]
    for kind in ("L1", "L2"):
        for c in C_VALS:
            model=LogisticRegression(l1_ratio=1.0 if kind=="L1" else 0.0, C=c,
                    solver="liblinear" if kind=="L1" else "lbfgs",max_iter=1000,random_state=SEED)
            pipe=make_pipeline(model).fit(train,y)
            nz.append({"name":f"LR_{kind}_C{c:g}","nonzero":int(np.sum(np.abs(pipe['model'].coef_)>1e-6)),
                       "total":int(pipe['model'].coef_.size)})
    pd.DataFrame(nz).to_csv(ptables/"regularization.csv",index=False)
    summary=summary.merge(pd.DataFrame(nz)[["name","nonzero"]],how="left",on="name")

    # Избыточная глубина даёт рост обучения и падение валидации.
    depth_rows=[]
    a,b = folds[-1]
    for depth in (3,5,8,12,20,None):
        clf=make_pipeline(DecisionTreeClassifier(max_depth=depth,min_samples_leaf=5,
                                                 random_state=SEED))
        clf.fit(train.iloc[a],y.iloc[a])
        depth_rows.append({"max_depth":depth if depth is not None else 30,
                           "train_roc_auc":roc_auc_score(y.iloc[a],clf.predict_proba(train.iloc[a])[:,1]),
                           "val_roc_auc":roc_auc_score(y.iloc[b],clf.predict_proba(train.iloc[b])[:,1])})
    pd.DataFrame(depth_rows).to_csv(ptables/"tree_depth.csv",index=False,float_format="%.6f")
    plot_depth(depth_rows,pfig/"fig_tree_depth.png")

    # Подбор двух перспективных семейств только по CV на обучающем периоде.
    # Кандидаты заранее ограничены: L2 (разная регуляризация) и гист. бустинг.
    tune = [
        ("LR_L2_tuned_C0.3",LogisticRegression(C=.3,max_iter=1000,random_state=SEED),False),
        ("LR_L2_tuned_C3",LogisticRegression(C=3,max_iter=1000,random_state=SEED),False),
        ("Hist_Boost_tuned_0.05_120",HistGradientBoostingClassifier(
            max_iter=120,learning_rate=.05,max_leaf_nodes=15,min_samples_leaf=45,random_state=SEED),True),
        ("Hist_Boost_tuned_0.08_120",HistGradientBoostingClassifier(
            max_iter=120,learning_rate=.08,max_leaf_nodes=15,min_samples_leaf=60,random_state=SEED),True),
    ]
    for name,model,dense in tune:
        print(f"[TUNING] {name}",flush=True)
        rows=experiment(name,model,train,y,folds,extended=True,dense=dense)
        records.extend(rows)
        detail=pd.DataFrame(records)
        detail.to_csv(ptables/"experiments_folds.csv",index=False,float_format="%.6f")
        sr=pd.DataFrame(rows)
        summary=pd.concat([summary,pd.DataFrame([{
          "name":name,"roc_auc_mean":sr["roc_auc"].mean(),"roc_auc_std":sr["roc_auc"].std(),
          "pr_auc_mean":sr["pr_auc"].mean(),"recall_mean":sr["recall_at_05"].mean(),
          "f1_mean":sr["f1_at_05"].mean(),"brier_mean":sr["brier"].mean(),
          "fit_s_mean":sr["fit_s"].mean(),"folds":FOLDS,"nonzero":np.nan}])],ignore_index=True)

    plot_regularization(summary,pfig/"fig_regularization.png")
    plot_comparison(summary,pfig/"fig_models_cv.png")
    summary.sort_values("roc_auc_mean",ascending=False).to_csv(ptables/"experiments_summary.csv",index=False,float_format="%.6f")

    # Сначала выбираем семейство по лучшей конфигурации на временной CV.
    # Основной критерий — ROC-AUC; разброс и время служат дополнительными
    # критериями при равном ROC-AUC, а не заменяют оценку качества.
    def family_of(name):
        for prefix in ("Hist_Boost", "LR_", "Random_Forest", "Tree_", "Naive_Bayes"):
            if name.startswith(prefix):
                return "LR" if prefix == "LR_" else prefix.rstrip("_")
        raise ValueError(f"Неизвестное семейство модели: {name}")

    scored = summary.loc[
        ~summary["name"].str.contains("base_features")
        & (summary["name"] != "Dummy_prior")
    ].copy()
    scored["family"] = scored["name"].map(family_of)
    rank_columns = ["roc_auc_mean", "roc_auc_std", "fit_s_mean"]
    rank_ascending = [False, True, True]
    family_leaders = (
        scored.sort_values(rank_columns, ascending=rank_ascending)
        .drop_duplicates("family")
    )
    selected_family = str(family_leaders.iloc[0]["family"])
    best_auc = float(scored["roc_auc_mean"].max())

    # Затем выбираем конфигурацию только внутри победившего семейства.
    family_candidates = scored.loc[scored["family"] == selected_family].copy()
    best_family_auc = float(family_candidates["roc_auc_mean"].max())
    close = family_candidates.loc[
        family_candidates["roc_auc_mean"] >= best_family_auc - 0.005
    ].copy()

    if selected_family == "Hist_Boost":
        # Число итераций получаем из определений моделей, не из их названий.
        model_by_name = {name: model for name, model, _, _ in registry}
        model_by_name.update({name: model for name, model, _ in tune})
        close["max_iter"] = close["name"].map(
            lambda name: model_by_name[name].get_params()["max_iter"]
        )
        choice = close.sort_values(
            ["max_iter", "roc_auc_mean", "roc_auc_std"],
            ascending=[True, False, True],
        ).iloc[0]
    else:
        # Для разных алгоритмов числа итераций несопоставимы.
        choice = close.sort_values(
            rank_columns, ascending=rank_ascending
        ).iloc[0]
    choice_name=str(choice["name"])
    mapping={name:(model,extended,dense) for name,model,extended,dense in registry}
    mapping.update({name:(model,True,dense) for name,model,dense in tune})
    final_model,extended,dense=mapping[choice_name]
    pipe=make_pipeline(clone(final_model),extended=extended,dense=dense).fit(train,y)
    model_file=models/"model_v1.joblib"
    joblib.dump(pipe,model_file,compress=3)
    # Сохранение отдельно предобработчика для повторного использования.
    joblib.dump(pipe[:-1],models/"preprocessor_v1.joblib",compress=3)
    feature_table=pipe[:-1].transform(train)
    if sparse.issparse(feature_table):
        sparse.save_npz(root/"data/processed/train_features.npz",feature_table.tocsr())
    else:
        np.save(root/"data/processed/train_features.npy",feature_table)
    # Проверка идемпотентности двух независимых преобразований.
    p1=pipe[:-1].transform(train.iloc[:1000]); p2=pipe[:-1].transform(train.iloc[:1000]);
    delta=p1-p2
    repeated = bool(delta.nnz==0 if sparse.issparse(delta) else np.array_equal(p1,p2,equal_nan=True))
    assert repeated, "Преобразования должны быть детерминированными"
    metadata={
      "version":"v1", "created_utc":datetime.now(timezone.utc).isoformat(),
      "data_file":"data/initial/initial.csv", "data_sha256":sha256(source),
      "all_initial_cleaning":clean_info,"train_start":str(arrival_dates(train).min().date()),
      "train_end":str(arrival_dates(train).max().date()),
      "reserved_test_period":"2016-07-01..2016-10-31 (not accessed in scoring)",
      "n_train":len(train),"n_test_reserved":int((dates >= pd.Timestamp(TRAIN_END)).sum()),
      "positive_share_train":float(y.mean()),"seed":SEED,"cv":"TimeSeriesSplit unique arrival dates",
      "folds":fold_meta,"primary_metric":"mean ROC-AUC", "secondary_metrics":["PR-AUC","recall_at_05","Brier"],
      "selection_rule":(
          "choose family by maximum mean CV ROC-AUC (std and fit time as tie-breakers); "
          "within Hist_Boost family, if mean ROC-AUC differs by at most 0.005, "
          "prefer lower max_iter"
      ),
      "cv_best_mean_roc_auc":best_auc,"selected_model":choice_name,
      "selected_cv_roc_auc":float(choice["roc_auc_mean"]),
      "selected_cv_pr_auc":float(choice["pr_auc_mean"]),
      "selected_cv_brier":float(choice["brier_mean"]),
      "feature_set":"extended" if extended else "base",
      "feature_count":int(feature_table.shape[1]),
      "deterministic_transform_twice":repeated,
      "python_version":platform.python_version(),"pandas_version":pd.__version__,
      "scikit_learn_version":sklearn.__version__,"numpy_version":np.__version__,
      "scipy_version":scipy.__version__,"hyperparameters":final_model.get_params(),
      "git_revision":"9c64236 (uploaded archive)",
    }
    (models/"model_v1.json").write_text(json.dumps(metadata,indent=2,ensure_ascii=False,default=str),encoding="utf-8")
    if choice_name.startswith("LR_"):
        names=pipe["columns"].get_feature_names_out()
        coef=pd.DataFrame({"feature":names,"coefficient":pipe["model"].coef_.reshape(-1)})
        coef.sort_values("coefficient",key=abs,ascending=False).to_csv(ptables/"model_coefficients.csv",index=False,float_format="%.6f")
    print("DONE",json.dumps({"selected":choice_name,"cv_roc_auc":float(choice["roc_auc_mean"]),
                               "rows":len(train),"nfeatures":int(feature_table.shape[1]),
                               "repeatable":repeated},ensure_ascii=False),flush=True)


if __name__=="__main__":
    main()
