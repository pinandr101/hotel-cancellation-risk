"""Глава 4: python -m src.validation.evaluate (из корня проекта)."""
import json
import platform
from pathlib import Path
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (roc_auc_score, average_precision_score, brier_score_loss,
    precision_score, recall_score, f1_score, accuracy_score, confusion_matrix, roc_curve, precision_recall_curve)
from src.features.features import clean_data, arrival_dates, make_pipeline
from src.models.train import date_folds, sha256
from src.validation.quality import check_quality, label_mask, KEYS

P = json.loads(Path(__file__).with_name('protocol.json').read_text(encoding='utf-8'))
T = Path('reports/validation'); F = T/'figures'


def metrics(y,p,t):
    pred = p >= t
    tn,fp,fn,tp = confusion_matrix(y,pred,labels=[0,1]).ravel()
    return dict(roc_auc=roc_auc_score(y,p) if len(np.unique(y))==2 else None,
        pr_auc=average_precision_score(y,p) if np.any(y==1) else None, brier=brier_score_loss(y,p),
        precision=precision_score(y,pred,zero_division=0), recall=recall_score(y,pred,zero_division=0),
        f1=f1_score(y,pred,zero_division=0), accuracy=accuracy_score(y,pred),
        tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp), cost=int(P['cost_fn']*fn+P['cost_fp']*fp),
        n=len(y), actual=float(np.mean(y)), predicted=float(np.mean(p)))


def choose_threshold(y,p):
    rows=[]
    for t in np.arange(0,1.001,P['threshold_grid_step']):
        t=round(float(t),2); pred=p>=t
        tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
        rows.append(dict(threshold=t, cost=int(P['cost_fn']*fn+P['cost_fp']*fp), precision=tp/max(tp+fp,1), recall=tp/max(tp+fn,1), share=float(pred.mean())))
    grid=pd.DataFrame(rows); feasible=grid[(grid.precision>=P['min_precision']) & (grid.share>0)]
    if feasible.empty: raise ValueError('Нет порога с требуемой точностью')
    high=float(feasible.sort_values(['cost','threshold']).iloc[0].threshold)
    lower=grid[(grid.threshold<high)&(grid.share<=P['max_attention_share'])]
    if lower.empty: raise ValueError('Ограничение нагрузки несовместимо с верхним порогом')
    return float(lower.threshold.min()),high,grid


def savefig(name):
    plt.tight_layout(); plt.savefig(F/f'{name}.png',dpi=180,bbox_inches='tight'); plt.close()


def main():
    T.mkdir(parents=True,exist_ok=True); F.mkdir(exist_ok=True)
    rng=np.random.default_rng(P['seed'])
    meta=json.loads(Path('models/model_v1.json').read_text())
    path=Path(meta['data_file']); assert sha256(path)==meta['data_sha256']
    raw=pd.read_csv(path); dates=arrival_dates(raw)
    tr,_=clean_data(raw[dates<'2016-07-01'],True); tr=tr.reset_index(drop=True)
    model=joblib.load('models/model_v1.joblib'); ytr=tr.is_canceled.to_numpy()
    oof=np.full(len(tr),np.nan)
    for a,b in date_folds(arrival_dates(tr)):
        candidate=clone(model); candidate.fit(tr.iloc[a],ytr[a]); oof[b]=candidate.predict_proba(tr.iloc[b])[:,1]
    mask=np.isfinite(oof); low,high,grid=choose_threshold(ytr[mask],oof[mask]); grid.to_csv(T/'threshold_grid.csv',index=False)
    threshold={'tau1':low,'tau2':high,'oof':metrics(ytr[mask],oof[mask],high),'oof_standard':metrics(ytr[mask],oof[mask],.5),'attention_share':float((oof[mask]>=low).mean())}
    (T/'thresholds.json').write_text(json.dumps(threshold,indent=2))
    # Все правила и пороги фиксированы до прогнозов на тесте.
    print('thresholds',threshold,flush=True)
    test,_=clean_data(raw[dates>='2016-07-01'],True); test=test.reset_index(drop=True); y=test.is_canceled.to_numpy()
    p=model.predict_proba(test)[:,1]; base=np.full(len(y),ytr.mean())
    tuned=make_pipeline(HistGradientBoostingClassifier(max_iter=120,learning_rate=.08,max_leaf_nodes=15,min_samples_leaf=60,random_state=42),True,True).fit(tr,ytr)
    rf=make_pipeline(RandomForestClassifier(n_estimators=100,max_depth=12,min_samples_leaf=25,random_state=42,n_jobs=2),True,False).fit(tr,ytr)
    q=tuned.predict_proba(test)[:,1]; r=rf.predict_proba(test)[:,1]
    rows=[{'model':name,'threshold':t,**metrics(y,prob,t)} for name,prob,t in [('Dummy_prior',base,.5),('Hist_Boost',p,.5),('Hist_Boost',p,high),('Hist_Boost_tuned',q,.5),('Random_Forest',r,.5)]]
    pd.DataFrame(rows).to_csv(T/'test_metrics.csv',index=False)
    # Парный бутстреп по датам заезда: сохраняется внутридневная зависимость.
    groups=[np.asarray(v) for v in test.groupby(arrival_dates(test)).indices.values()]
    boots=[]
    for _ in range(P['bootstrap_repeats']):
        ix=np.concatenate([groups[i] for i in rng.integers(0,len(groups),len(groups))]); yy=y[ix]
        a=roc_auc_score(yy,p[ix]); pred=p[ix]>=high
        boots.append([a,average_precision_score(yy,p[ix]),brier_score_loss(yy,p[ix]),precision_score(yy,pred,zero_division=0),recall_score(yy,pred,zero_division=0),a-.5,a-roc_auc_score(yy,q[ix]),a-roc_auc_score(yy,r[ix])])
    boot=pd.DataFrame(boots,columns=['roc_auc','pr_auc','brier','precision','recall','gain_baseline','diff_tuned','diff_rf']); boot.to_csv(T/'bootstrap.csv',index=False)
    ci=boot.quantile([.025,.975]).T; ci.columns=['lower','upper']; ci.to_csv(T/'confidence_intervals.csv')
    print('test',rows[2],flush=True)
    fig,ax=plt.subplots(1,2,figsize=(9,4))
    for name,prob in [('Бустинг',p),('Частотный ориентир',base)]:
        fpr,tpr,_=roc_curve(y,prob); ax[0].plot(fpr,tpr,label=name)
        pr,re,_=precision_recall_curve(y,prob); ax[1].plot(re,pr,label=name)
    ax[0].set(xlabel='Доля ложных срабатываний',ylabel='Полнота',title='ROC-кривая'); ax[1].set(xlabel='Полнота',ylabel='Точность',title='PR-кривая')
    for a in ax:a.legend(fontsize=8);a.grid(alpha=.2)
    savefig('roc_pr')
    fig,ax=plt.subplots(1,2,figsize=(8,3.5))
    for a,t in zip(ax,[.5,high]):
        cm=confusion_matrix(y,p>=t); a.imshow(cm,cmap='Blues'); a.set(xticks=[0,1],yticks=[0,1],xlabel='Прогноз',ylabel='Факт',title=f'Порог {t:.2f}')
        for i in range(2):
            for j in range(2):a.text(j,i,str(cm[i,j]),ha='center',va='center',color='white' if cm[i,j]>cm.max()/2 else 'black')
    savefig('confusion')
    fig,ax=plt.subplots(1,2,figsize=(9,3.7)); ax[0].plot(grid.threshold,grid.cost); ax[0].axvline(high,ls='--'); ax[0].set(xlabel='Порог',ylabel='Стоимость, усл. ед.',title='Валидационные ошибки')
    a,b=calibration_curve(y,p,n_bins=10,strategy='quantile');ax[1].plot(b,a,'o-',label='Бустинг');ax[1].plot([0,1],[0,1],'--',label='Идеальная калибровка');ax[1].set(xlabel='Средний прогноз',ylabel='Фактическая доля',title='Калибровка на тесте');ax[1].legend(fontsize=8);savefig('threshold_calibration')
    slices=[]
    for col,values in [('hotel',test.hotel),('lead_time',pd.cut(test.lead_time,[-1,7,30,90,180,800])),('deposit_type',test.deposit_type)]:
        for v in values.unique():
            ix=np.asarray(values==v); slices.append(dict(slice=col,group=str(v),**metrics(y[ix],p[ix],high)))
    pd.DataFrame(slices).to_csv(T/'slices.csv',index=False)
    # Перестановка исходных полей (производные пересчитываются согласованно).
    fields=['hotel','lead_time','arrival_date_month','arrival_date_day_of_month','stays_in_weekend_nights','stays_in_week_nights','adults','children','babies','meal','country','market_segment','distribution_channel','is_repeated_guest','previous_cancellations','previous_bookings_not_canceled','reserved_room_type','deposit_type','agent','company','customer_type','adr','required_car_parking_spaces','total_of_special_requests']
    # Месяц и день переставляются совместно, чтобы не создавать несуществующих дат.
    fields=[c for c in fields if c!='arrival_date_day_of_month']; importance=[]
    ref=roc_auc_score(y,p)
    for c in fields:
        drops=[]
        for _ in range(3):
            z=test.copy(); perm=rng.permutation(len(z)); cols=[c] if c!='arrival_date_month' else [c,'arrival_date_day_of_month','arrival_date_year']; z[cols]=test[cols].iloc[perm].to_numpy(); drops.append(ref-roc_auc_score(y,model.predict_proba(z)[:,1]))
        importance.append(dict(feature=c,mean=np.mean(drops),std=np.std(drops)))
    imp=pd.DataFrame(importance).sort_values('mean',ascending=False); imp.to_csv(T/'importance.csv',index=False)
    print('importance',imp.head(),flush=True)
    top=imp.head(10).iloc[::-1]; plt.figure(figsize=(7,4));plt.barh(top.feature,top['mean'],xerr=top['std']);plt.xlabel('Снижение ROC-AUC');savefig('importance')
    # PDP для трёх ведущих полей; фиксируем остальные признаки.
    sample=test.sample(n=min(2500,len(test)),random_state=42); pdp=[];fig,axs=plt.subplots(1,3,figsize=(10,3.6))
    for c,ax in zip(imp.feature.head(3),axs):
        vals=(np.unique(np.quantile(tr[c].dropna(),np.linspace(.05,.95,10))) if pd.api.types.is_numeric_dtype(tr[c]) else tr[c].value_counts().head(6).index.tolist())
        if c in ['lead_time','required_car_parking_spaces','total_of_special_requests','previous_cancellations']: vals=np.unique(np.rint(vals).astype(int))
        for v in vals:
            z=sample.copy();z[c]=v; pdp.append(dict(feature=c,value=str(v),probability=model.predict_proba(z)[:,1].mean()))
        pts=[x for x in pdp if x['feature']==c]; ax.plot(range(len(pts)),[x['probability'] for x in pts],'o-');ax.set_xticks(range(len(pts)),[x['value'] for x in pts],rotation=55,fontsize=8);ax.set_title(c,fontsize=9);ax.set_ylabel('Средняя вероятность');ax.set_ylim(0,1)
    pd.DataFrame(pdp).to_csv(T/'pdp.csv',index=False);savefig('pdp')
    locals_=[]
    for kind,mask in [('TP',(y==1)&(p>=high)),('FP',(y==0)&(p>=high)),('FN',(y==1)&(p<high))]:
        ix=np.flatnonzero(mask); i=ix[np.argsort(p[ix])[len(ix)//2]]; one=test.iloc[[i]].copy(); effects=[]
        for c in fields:
            if c=='arrival_date_month':continue
            typ=tr[c].median() if pd.api.types.is_numeric_dtype(tr[c]) else tr[c].mode().iloc[0]
            z=one.copy();z[c]=typ; effects.append(dict(feature=c,value=str(one[c].iloc[0]),typical=str(typ),delta=float(p[i]-model.predict_proba(z)[0,1])))
        locals_.append(dict(kind=kind,row=int(i),actual=int(y[i]),probability=float(p[i]),effects=sorted(effects,key=lambda v:abs(v['delta']),reverse=True)[:5]))
    (T/'local.json').write_text(json.dumps(locals_,indent=2,ensure_ascii=False),encoding='utf-8')
    robustness=[]
    for name in ['original','noise','missing']:
        z=test.copy()
        if name=='noise':
            z['adr']=(z.adr*(1+rng.normal(0,.1,len(z)))).clip(0,1000);z['lead_time']=(z.lead_time*(1+rng.normal(0,.1,len(z)))).round().clip(0,800)
        if name=='missing':
            for c in ['country','adr']:z.loc[rng.choice(len(z),int(.2*len(z)),replace=False),c]=np.nan
        robustness.append(dict(scenario=name,**metrics(y,model.predict_proba(z)[:,1],high)))
    pd.DataFrame(robustness).to_csv(T/'robustness.csv',index=False)
    batches=[]; quality={}; periods=[]
    for i,path in enumerate(sorted(Path('data/incoming').glob('batch_*.csv'))):
        start=pd.Timestamp('2016-11-01')+pd.DateOffset(months=2*i); end=start+pd.DateOffset(months=2); df=pd.read_csv(path)
        out,rep=check_quality(df,raw,tr,start,end,periods); quality[path.stem]=rep
        if not rep['ok']:continue
        periods.append((start,end)); prob=model.predict_proba(out)[:,1]; m=label_mask(out); rep['invalid_labels']=int((~m).sum()); mm=metrics(pd.to_numeric(out.loc[m,'is_canceled']).to_numpy(),prob[m.to_numpy()],high) if m.any() else {'roc_auc':None,'actual':None,'predicted':float(prob.mean()),'n':0}
        flags=[]
        if mm['roc_auc'] is not None and (mm['roc_auc']<P['min_roc_auc'] or ref-mm['roc_auc']>P['max_auc_drop']):flags.append('AUC')
        if mm['actual'] is not None and abs(mm['actual']-mm['predicted'])>P['max_probability_gap']:flags.append('gap')
        if any(v>P['max_psi'] for v in rep['psi'].values()):flags.append('PSI')
        batches.append(dict(batch=path.stem,excluded=rep['excluded'],**mm,**{'psi_'+k:v for k,v in rep['psi'].items()},flags=','.join(flags)))
    bdf=pd.DataFrame(batches); bdf.to_csv(T/'batches.csv',index=False)
    # Контролируемое повреждение копии; отдельный структурный сценарий.
    bad=pd.read_csv('data/incoming/batch_01.csv').head(300).copy(); bad.loc[bad.index[:3],'lead_time']=-1;bad.loc[bad.index[3:6],'adr']=-1;bad.loc[bad.index[6:9],'adults']=-1;bad.loc[bad.index[9:12],'deposit_type']='INVALID';bad.loc[bad.index[12:30],'country']=np.nan;bad.loc[bad.index[30:33],'is_canceled']=9
    bad.to_csv(T/'corrupted_demo.csv',index=False); good,rep=check_quality(bad,raw,tr,'2016-11-01','2017-01-01');demo_proba=model.predict_proba(good)[:,1]; demo_mask=label_mask(good); rep['invalid_labels']=int((~demo_mask).sum()); rep['predictions_saved']=len(good); pd.DataFrame({'source_row':good.index,'probability':demo_proba,'valid_label':demo_mask.to_numpy()}).to_csv(T/'corrupted_predictions.csv',index=False); quality['corrupted']=rep
    _,quality['missing_column']=check_quality(bad.drop(columns='hotel'),raw,tr,'2016-11-01','2017-01-01')
    wrong=bad.copy();wrong.loc[wrong.index[0],'arrival_date_day_of_month']=99;_,quality['invalid_date']=check_quality(wrong,raw,tr,'2016-11-01','2017-01-01')
    (T/'quality.json').write_text(json.dumps(quality,indent=2,ensure_ascii=False),encoding='utf-8')
    fig,ax=plt.subplots(2,1,figsize=(8,6));x=np.arange(len(bdf));ax[0].plot(x,bdf.roc_auc,'o-',label='ROC-AUC');ax[0].plot(x,bdf.actual,'o-',label='Факт');ax[0].plot(x,bdf.predicted,'o-',label='Средний прогноз');ax[0].axhline(.85,ls='--',color='gray');ax[0].legend();ax[0].set_ylabel('Доля / метрика');
    for c in KEYS:ax[1].plot(x,bdf['psi_'+c],'o-',label=c)
    ax[1].axhline(.2,ls='--',color='gray');ax[1].set_ylabel('PSI');ax[1].legend(ncol=3,fontsize=8)
    for a in ax:a.set_xticks(x,bdf.batch);a.grid(alpha=.2)
    savefig('batches')
    m=rows[2]; acceptance={'auc':m['roc_auc']>=P['min_roc_auc'],'gain':m['roc_auc']-.5>=P['min_auc_gain'],'precision':m['precision']>=P['min_precision'],'recall':m['recall']>=P['min_recall'],'brier':m['brier']<rows[0]['brier']}
    passport=dict(version='v1',purpose='Retrospective demonstration of hotel cancellation risk; not approved for operational decisions',training={'start':meta['train_start'],'end':meta['train_end'],'n':meta['n_train'],'feature_count':meta['feature_count'],'data_sha256':meta['data_sha256'],'parameters':meta['hyperparameters']},test_period='2016-07-01..2016-10-31',limitations=['No historical snapshots of booking fields','Probability underestimation','Temporal drift','Low test recall'],model_sha256=sha256('models/model_v1.joblib'),environment={'python':platform.python_version(),'pandas':pd.__version__,'sklearn':sklearn.__version__,'numpy':np.__version__},thresholds=threshold,acceptance=acceptance,test=m,confidence_intervals=ci.to_dict(orient='index'),importance=imp.head(5).feature.tolist(),monitoring=P,decision='restricted_retrospective' if all(acceptance.values()) else 'revision_required')
    (T/'model_card.json').write_text(json.dumps(passport,indent=2,ensure_ascii=False),encoding='utf-8');print('done',acceptance,flush=True)

if __name__=='__main__':main()
