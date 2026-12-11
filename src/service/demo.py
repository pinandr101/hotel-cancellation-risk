import json, time, sys
from pathlib import Path
from playwright.sync_api import sync_playwright
from src.service import system
from src.features.features import REQUIRED
def example():
    row=pd.read_csv(system.ROOT/"data/incoming/batch_01.csv").iloc[0][REQUIRED].to_dict()
    return {k:None if pd.isna(v) else int(v) if isinstance(v,float) and k!="adr" and v.is_integer() else v for k,v in row.items()}
import httpx, numpy as np, pandas as pd
out=Path('reports/integration'); out.mkdir(exist_ok=True)
# test broken structure before first load; separate file is generated from existing data
if system.snapshot()['history']:
    raise SystemExit('Для демонстрации задайте новый каталог HOTEL_STATE; сервер должен использовать тот же каталог')
bad=system.STATE/'broken.csv';bad.parent.mkdir(parents=True,exist_ok=True)
pd.read_csv('data/incoming/batch_01.csv').head(30).drop(columns='hotel').to_csv(bad,index=False)
results={'bad':system.process(bad,'2016-11-01','2017-01-01'),'batches':[]}
with sync_playwright() as pw:
    browser=pw.chromium.launch(executable_path=__import__('os').environ.get('HOTEL_CHROMIUM'),headless=True,args=['--no-sandbox','--disable-dev-shm-usage'])
    page=browser.new_page(viewport={'width':1200,'height':1150},device_scale_factor=1)
    for path in sorted(Path('data/incoming').glob('batch_*.csv')):
        r=system.process(path);results['batches'].append(r); print(r,flush=True)
        page.set_content(httpx.get('http://127.0.0.1:8765/').raise_for_status().text);page.screenshot(path=str(out/(path.stem+'.png')),full_page=True)
    browser.close()
results['duplicate']=system.process('data/incoming/batch_01.csv')
s=system.snapshot(); results['history']=s['history']; results['active']=s['active']
# rollback to original and restore actual promoted version
system.rollback('v1'); results['rollback']=httpx.get('http://127.0.0.1:8765/health').json();system.rollback(s['active']);results['restored']=httpx.get('http://127.0.0.1:8765/health').json()
with httpx.Client(base_url='http://127.0.0.1:8765') as c:
    payload=example(); results['api_example']=c.post('/predict',json=payload).json(); results['api_request']=payload
    ts=[]
    for _ in range(50):
        t=time.perf_counter(); resp=c.post('/predict',json=payload); resp.raise_for_status();ts.append(1000*(time.perf_counter()-t))
    results['api_ms']={'n':len(ts),'p50':float(np.median(ts)),'p95':float(np.percentile(ts,95)),'max':max(ts)}
with system.connect() as db:
    results['counts']={x:db.execute(f'SELECT COUNT(*) FROM {x}').fetchone()[0] for x in ['batches','predictions','versions','kpis','daily']}
    results['journal']=[dict(r) for r in db.execute('SELECT * FROM journal')]
(out/'demo.json').write_text(system.dump(results),encoding='utf-8')
