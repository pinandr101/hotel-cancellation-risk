"""Пакетная обработка, витрина SQLite и управление версиями."""
import argparse
import hashlib
import json
import os
import platform
import sklearn
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import roc_auc_score, brier_score_loss
from src.features.features import arrival_dates, clean_data
from src.validation.quality import check_quality, label_mask
from src.validation.evaluate import metrics, P

ROOT = Path(__file__).resolve().parents[2]
STATE = Path(os.environ.get('HOTEL_STATE', ROOT / 'data/processed/system'))
THRESHOLDS = json.loads((ROOT/'reports/validation/thresholds.json').read_text(encoding='utf-8'))
LOW, HIGH = THRESHOLDS['tau1'], THRESHOLDS['tau2']
BASE_AUC = json.loads((ROOT/'reports/validation/model_card.json').read_text(encoding='utf-8'))['test']['roc_auc']
SCHEMA = '''
CREATE TABLE IF NOT EXISTS versions(version TEXT PRIMARY KEY, path TEXT NOT NULL, metadata TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS settings(key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS batches(id TEXT PRIMARY KEY, sha TEXT UNIQUE NOT NULL, start TEXT NOT NULL, end TEXT NOT NULL, version TEXT NOT NULL REFERENCES versions(version), quality TEXT NOT NULL, metrics TEXT NOT NULL, flags TEXT NOT NULL, seconds REAL NOT NULL, source TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS predictions(batch TEXT REFERENCES batches(id), row_id INTEGER, hotel TEXT, arrival TEXT, probability REAL, risk TEXT, adr REAL, nights INTEGER, actual INTEGER, PRIMARY KEY(batch,row_id));
CREATE TABLE IF NOT EXISTS kpis(batch TEXT REFERENCES batches(id), hotel TEXT, count INTEGER, high_share REAL, at_risk REAL, expected REAL, actual REAL, adr REAL, mean_probability REAL, PRIMARY KEY(batch,hotel));
CREATE TABLE IF NOT EXISTS daily(batch TEXT REFERENCES batches(id), hotel TEXT, arrival TEXT, expected REAL, PRIMARY KEY(batch,hotel,arrival));
CREATE TABLE IF NOT EXISTS journal(id INTEGER PRIMARY KEY, created TEXT DEFAULT CURRENT_TIMESTAMP, batch TEXT, status TEXT, detail TEXT);
CREATE TABLE IF NOT EXISTS trials(batch TEXT PRIMARY KEY REFERENCES batches(id), incumbent TEXT, candidate TEXT, result TEXT NOT NULL);
'''


def dump(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, default=lambda x: x.item() if hasattr(x,'item') else str(x))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@contextmanager
def connect():
    STATE.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(STATE/'system.sqlite', timeout=60)
    db.row_factory = sqlite3.Row
    db.execute('PRAGMA foreign_keys=ON')
    db.execute('PRAGMA journal_mode=WAL')
    db.executescript(SCHEMA)
    db.execute('INSERT OR IGNORE INTO versions VALUES (?,?,?)', ('v1', str(ROOT/'models/model_v1.joblib'), dump({'initial': True, 'sha256': digest(ROOT/'models/model_v1.joblib'), 'data_sha256': digest(ROOT/'data/initial/initial.csv')})))
    db.execute("INSERT OR IGNORE INTO settings VALUES ('active','v1')")
    db.commit()
    try:
        yield db
        db.commit()
    except BaseException:
        db.rollback()
        raise
    finally:
        db.close()


def active(db):
    return db.execute("SELECT value FROM settings WHERE key='active'").fetchone()[0]


def load_model(db, version):
    row = db.execute('SELECT path,metadata FROM versions WHERE version=?',(version,)).fetchone()
    if row is None:
        raise ValueError('Неизвестная версия')
    meta = json.loads(row['metadata'])
    if digest(row['path']) != meta['sha256']:
        raise ValueError('Контрольная сумма модели не совпадает')
    return joblib.load(row['path'])


def risk(p):
    return np.where(p >= HIGH, 'Высокий', np.where(p >= LOW, 'Средний','Низкий'))


def initial():
    raw = pd.read_csv(ROOT/'data/initial/initial.csv')
    train, _ = clean_data(raw.loc[arrival_dates(raw)<pd.Timestamp('2016-07-01')], require_target=True)
    return raw, train


def journal(db, batch, status, detail):
    db.execute('INSERT INTO journal(batch,status,detail) VALUES (?,?,?)', (batch,status,dump(detail)))


def period(batch, start=None, end=None):
    if start and end:
        return pd.Timestamp(start), pd.Timestamp(end)
    if start or end or batch not in [f'batch_{i:02}' for i in range(1,6)]:
        raise ValueError('Укажите --start и --end (исключительная граница)')
    a = pd.Timestamp('2016-11-01')+pd.DateOffset(months=2*(int(batch[-2:])-1))
    return a, a+pd.DateOffset(months=2)


def training_rows(db, before, raw, base):
    frames, sources = [base], []
    for r in db.execute('SELECT * FROM batches WHERE end<=? ORDER BY start',(before,)):
        path = STATE/r['source']
        if digest(path)!=r['sha']:
            raise ValueError('Изменена сохранённая порция')
        out, q = check_quality(pd.read_csv(path),raw,base,r['start'],r['end'])
        out = out.loc[label_mask(out)].copy()
        if len(out):
            frames.append(out); sources.append({'batch':r['id'],'sha256':r['sha'],'rows':len(out)})
    return pd.concat(frames,ignore_index=True), sources


def process(path, start=None, end=None):
    """Одна транзакция на загрузку; контрольный файл не участвует в обучении."""
    t = time.perf_counter(); path=Path(path); batch=path.stem; sha=digest(path)
    a,b=period(batch,start,end); a,b=a.date().isoformat(),b.date().isoformat()
    with connect() as db:
        db.execute('BEGIN IMMEDIATE')
        old=db.execute('SELECT * FROM batches WHERE sha=? OR id=?',(sha,batch)).fetchone()
        if old:
            status='duplicate' if old['sha']==sha and old['start']==a and old['end']==b else 'rejected'
            journal(db,batch,status,{'reason':'already processed or conflicting identity'})
            return {'status':status,'batch':batch}
        raw,base=initial(); periods=[(r['start'],r['end']) for r in db.execute('SELECT start,end FROM batches')]
        if periods and a < max(e for _,e in periods):
            journal(db,batch,'rejected',{'reason':'out-of-order or overlapping period'})
            return {'status':'rejected','batch':batch}
        if a<'2016-11-01':
            journal(db,batch,'rejected',{'reason':'period overlaps initial data'})
            return {'status':'rejected','batch':batch}
        try:
            version=active(db)
            meta=json.loads(db.execute('SELECT metadata FROM versions WHERE version=?',(version,)).fetchone()[0])
            reference=base
            if not meta.get('initial'):
                cutoff=db.execute('SELECT start FROM batches WHERE id=?',(meta['control'],)).fetchone()[0]
                reference,_=training_rows(db,cutoff,raw,base)
            out,q=check_quality(pd.read_csv(path),raw,reference,a,b,periods)
        except (ValueError,TypeError,pd.errors.ParserError) as exc:
            journal(db,batch,'rejected',{'reason':str(exc)}); return {'status':'rejected','batch':batch}
        if not q['ok']:
            journal(db,batch,'rejected',q); return {'status':'rejected','batch':batch,'quality':q}
        version=active(db); model=load_model(db,version); prob=model.predict_proba(out)[:,1]
        labels=label_mask(out); q['invalid_labels']=int((~labels).sum())
        y=pd.to_numeric(out.loc[labels,'is_canceled']).to_numpy() if labels.any() else np.array([])
        mm=metrics(y,prob[labels.to_numpy()],HIGH) if len(y) else {'n':0,'roc_auc':None,'actual':None,'predicted':None,'brier':None}
        flags=[]
        auc=mm['roc_auc']
        if auc is not None and (auc<P['min_roc_auc'] or BASE_AUC-auc>P['max_auc_drop']): flags.append('AUC')
        if len(y) and abs(mm['actual']-mm['predicted'])>P['max_probability_gap']: flags.append('gap')
        if any(v>P['max_psi'] for v in q['psi'].values()): flags.append('PSI')
        if any(v['violations'] for k,v in q['checks'].items() if k!='DQ-11'): flags.append('DQ')
        if len(y): flags.append('scheduled')
        source=f'inputs/{sha}.csv'; (STATE/'inputs').mkdir(exist_ok=True); (STATE/source).write_bytes(path.read_bytes())
        db.execute('INSERT INTO batches VALUES (?,?,?,?,?,?,?,?,?,?)',(batch,sha,a,b,version,dump(q),dump(mm),dump(flags),0,source))
        dates=arrival_dates(out).dt.strftime('%Y-%m-%d'); nights=out.stays_in_weekend_nights+out.stays_in_week_nights
        rs=risk(prob)
        db.executemany('INSERT INTO predictions VALUES (?,?,?,?,?,?,?,?,?)',[(batch,int(idx),str(h),str(d),float(p),str(r),float(adr),int(n),int(v) if ok else None) for idx,h,d,p,r,adr,n,v,ok in zip(out.index,out.hotel,dates,prob,rs,out.adr,nights,out.get('is_canceled',pd.Series(None,index=out.index)),labels)])
        # Агрегаты и прогнозы записываются в одной транзакции.
        for hotel in ['all','City Hotel','Resort Hotel']:
            where='batch=?' if hotel=='all' else 'batch=? AND hotel=?'
            args=(batch,) if hotel=='all' else (batch,hotel)
            row=db.execute(f"SELECT COUNT(*), AVG(risk='Высокий'), COALESCE(SUM(probability*adr*nights),0), COALESCE(SUM(probability),0), AVG(actual), AVG(adr), AVG(probability) FROM predictions WHERE {where}",args).fetchone()
            db.execute('INSERT INTO kpis VALUES (?,?,?,?,?,?,?,?,?)',(batch,hotel,*row))
        db.execute('INSERT INTO daily SELECT batch,hotel,arrival,SUM(probability) FROM predictions WHERE batch=? GROUP BY batch,hotel,arrival',(batch,))
        elapsed=time.perf_counter()-t
        db.execute('UPDATE batches SET seconds=? WHERE id=?',(elapsed,batch)); journal(db,batch,'accepted',{'rows':len(out),'flags':flags,'seconds':elapsed})
        # Сначала фиксируются прогнозы и метрики; кандидат влияет только на следующую порцию.
        trial=compare_candidate(db,batch,version,a,raw,base,out,labels,model,prob,flags)
        return {'status':'accepted','batch':batch,'version':version,'seconds':elapsed,'total_seconds':time.perf_counter()-t,'trial':trial}


def compare_candidate(db,batch,version,before,raw,base,out,labels,model,prob,flags):
    train,sources=training_rows(db,before,raw,base)
    result={'decision':'deferred','reason':'Нет более ранней размеченной порции или независимого контроля'}
    candidate=None
    if sources and labels.any() and out.loc[labels,'is_canceled'].nunique()==2 and flags:
        challenger=clone(model); challenger.fit(train,train.is_canceled.astype(int))
        control=out.loc[labels]; y=control.is_canceled.astype(int); p0=prob[labels.to_numpy()]; p1=challenger.predict_proba(control)[:,1]
        old_auc,new_auc=roc_auc_score(y,p0),roc_auc_score(y,p1); old_b,new_b=brier_score_loss(y,p0),brier_score_loss(y,p1)
        candidate='candidate_'+batch+'_'+digest(STATE/db.execute('SELECT source FROM batches WHERE id=?',(batch,)).fetchone()[0])[:8]
        (STATE/'models').mkdir(exist_ok=True); target=STATE/'models'/f'{candidate}.joblib'; joblib.dump(challenger,target)
        result={'decision':'promoted' if new_auc>old_auc and new_auc>=P['min_roc_auc'] and new_b<=old_b else 'retained','old_auc':old_auc,'new_auc':new_auc,'old_brier':old_b,'new_brier':new_b,'train_rows':len(train),'sources':sources,'control':batch,'control_rows':len(control),'parameters':challenger['model'].get_params()}
        meta={**result,'sha256':digest(target),'data_sha256':digest(ROOT/'data/initial/initial.csv'),'parent':version,'thresholds':[LOW,HIGH],'environment':{'python':platform.python_version(),'sklearn':sklearn.__version__,'pandas':pd.__version__,'numpy':np.__version__},'code_sha256':digest(__file__),'features_sha256':digest(ROOT/'src/features/features.py'),'quality_sha256':digest(ROOT/'src/validation/quality.py')}
        db.execute('INSERT INTO versions VALUES (?,?,?)',(candidate,str(target),dump(meta)))
        if result['decision']=='promoted': db.execute("UPDATE settings SET value=? WHERE key='active'",(candidate,))
    db.execute('INSERT INTO trials VALUES (?,?,?,?)',(batch,version,candidate,dump(result))); journal(db,batch,'training',result)
    return result


def rollback(version):
    with connect() as db:
        db.execute('BEGIN IMMEDIATE'); previous=active(db); load_model(db,version)
        db.execute("UPDATE settings SET value=? WHERE key='active'",(version,)); journal(db,None,'rollback',{'from':previous,'to':version})


def snapshot(hotel=None):
    with connect() as db:
        batches=[dict(r) for r in db.execute('SELECT * FROM batches ORDER BY start')]
        stored={r['batch']:dict(r) for r in db.execute('SELECT * FROM kpis WHERE hotel=?',(hotel or 'all',))}
        pred=pd.read_sql_query('SELECT * FROM predictions ORDER BY batch,row_id',db)
        current=active(db)
    if hotel: pred=pred.loc[pred.hotel==hotel]
    history=[]
    for b in batches:
        k=stored[b['id']].copy(); k.pop('hotel')
        history.append(dict(**k,version=b['version'],quality=json.loads(b['quality']),metrics=json.loads(b['metrics']),flags=json.loads(b['flags']),seconds=b['seconds']))
    latest=pred.loc[pred.batch==history[-1]['batch']] if history else pred
    daily=latest.groupby(['hotel','arrival'],as_index=False).probability.sum().rename(columns={'probability':'expected'})
    return {'active':current,'history':history,'latest':latest,'daily':daily}


def main():
    p=argparse.ArgumentParser(); s=p.add_subparsers(dest='command',required=True); a=s.add_parser('process');a.add_argument('file');a.add_argument('--start');a.add_argument('--end');r=s.add_parser('rollback');r.add_argument('version');s.add_parser('status');args=p.parse_args()
    if args.command=='process': print(dump(process(args.file,args.start,args.end)))
    elif args.command=='rollback': rollback(args.version)
    else:
        d=snapshot();print(dump({'active':d['active'],'history':d['history']}))

if __name__=='__main__': main()
