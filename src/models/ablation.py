"""Отдельная оценка пользы инженерии признаков и анализ коэффициентов.
Запуск: python -m src.models.ablation
"""
from pathlib import Path

import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from src.features.features import arrival_dates, load_ready_data, make_pipeline
from src.models.train import date_folds, experiment, SEED, TRAIN_END


def main():
    root = Path(__file__).resolve().parents[2]
    data,_=load_ready_data(root/'data/initial/initial.csv', require_target=True)
    data=data.loc[arrival_dates(data)<pd.Timestamp(TRAIN_END)].copy()
    data=data.assign(_date=arrival_dates(data)).sort_values('_date',kind='stable').drop(columns='_date')
    y=data['is_canceled'].astype(int)
    folds=list(date_folds(arrival_dates(data)))
    models={
      'LR_L2_C0.01':(LogisticRegression(C=.01, max_iter=1000, random_state=SEED),False),
      'Hist_Boost':(HistGradientBoostingClassifier(max_iter=80,max_leaf_nodes=15,
                        learning_rate=.08,min_samples_leaf=45,random_state=SEED),True),
    }
    rows=[]
    for name,(model,dense) in models.items():
        for include in (False,True):
            nm=name+('_derived' if include else '_no_derived')
            # experiment(...): операция задана явной идентичной CV; подстановка в make_pipeline
            for fold_no,(tr,va) in enumerate(folds,1):
                from time import perf_counter
                from sklearn.metrics import roc_auc_score, average_precision_score
                pp=make_pipeline(model,extended=True,dense=dense,include_derived=include)
                t=perf_counter(); pp.fit(data.iloc[tr],y.iloc[tr]);fit_s=perf_counter()-t
                proba=pp.predict_proba(data.iloc[va])[:,1]
                rows.append({'name':nm,'fold':fold_no,'roc_auc':roc_auc_score(y.iloc[va],proba),
                             'pr_auc':average_precision_score(y.iloc[va],proba),'fit_s':fit_s})
    out=root/'reports/tables'
    pd.DataFrame(rows).to_csv(out/'derived_features_ablation_folds.csv',index=False,float_format='%.6f')
    tbl=pd.DataFrame(rows).groupby('name').agg(roc_auc_mean=('roc_auc','mean'),
            roc_auc_std=('roc_auc','std'),pr_auc_mean=('pr_auc','mean')).reset_index()
    tbl.to_csv(out/'derived_features_ablation_summary.csv',index=False,float_format='%.6f')
    logistic=make_pipeline(LogisticRegression(C=.01,max_iter=1000,random_state=SEED)).fit(data,y)
    cols=logistic['columns'].get_feature_names_out()
    coef=pd.DataFrame({'feature':cols,'coefficient':logistic['model'].coef_.reshape(-1)})
    coef.sort_values('coefficient',key=abs,ascending=False).to_csv(out/'logistic_coefficients.csv',
                                                                    index=False,float_format='%.6f')
    print(tbl.to_string(index=False),flush=True)


if __name__=='__main__': main()
