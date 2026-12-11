import json, tempfile, hashlib
from pathlib import Path
from src.service import system

def checksums():
 with system.connect() as db:
  rows=[tuple(r) for r in db.execute('SELECT batch,row_id,hotel,arrival,probability,risk,adr,nights,actual FROM predictions ORDER BY batch,row_id')]
  return {'predictions_sha256':hashlib.sha256(system.dump(rows).encode()).hexdigest(),'count':len(rows),'versions':[(r['id'],r['version']) for r in db.execute('SELECT id,version FROM batches ORDER BY start')],'active':system.active(db)}
first=checksums()
with tempfile.TemporaryDirectory() as tmp:
 system.STATE=Path(tmp)
 for p in sorted(Path('data/incoming').glob('batch_*.csv')):system.process(p)
 second=checksums()
assert first==second,(first,second)
Path('reports/integration/reproducibility.json').write_text(system.dump({'first':first,'second':second,'identical':first==second}),encoding='utf-8')
print('identical',first)
