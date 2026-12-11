import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import pandas as pd
from fastapi.testclient import TestClient
from src.features.features import REQUIRED
from src.service import system
from src.service.api import app


def example():
    row=pd.read_csv(system.ROOT/'data/incoming/batch_01.csv').iloc[0][REQUIRED].to_dict()
    return {k:None if pd.isna(v) else int(v) if isinstance(v,float) and k!='adr' and v.is_integer() else v for k,v in row.items()}

class ServiceTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.patch=patch.object(system,'STATE',Path(self.tmp.name));self.patch.start();self.addCleanup(self.patch.stop)
        self.client=TestClient(app)

    def test_prediction(self):
        r=self.client.post('/predict',json=example()); self.assertEqual(r.status_code,200); self.assertTrue(0<=r.json()['probability']<=1); self.assertEqual(r.json()['version'],'v1')

    def test_invalid_lead_and_target(self):
        for update in [{'lead_time':-1},{'is_canceled':1},{'arrival_date_day_of_month':31},{'lead_time':'1'}]:
            with self.subTest(update=update): self.assertEqual(self.client.post('/predict',json={**example(),**update}).status_code,422)

    def test_health_and_empty_kpi(self):
        self.assertEqual(self.client.get('/health').json()['status'],'ok'); self.assertEqual(self.client.get('/kpi').json()['history'],[])

    def test_batch_and_idempotence(self):
        file=system.ROOT/'data/incoming/batch_01.csv'; self.assertEqual(system.process(file)['status'],'accepted'); self.assertEqual(system.process(file)['status'],'duplicate')
        s=system.snapshot(); self.assertEqual(len(s['history']),1); self.assertEqual(s['history'][0]['count'],8280)
        self.assertAlmostEqual(s['history'][0]['expected'],s['daily'].expected.sum()); self.assertEqual(self.client.get('/kpi').status_code,200)
        single=self.client.post('/predict',json=example()).json()['probability']; self.assertAlmostEqual(single,s['latest'].iloc[0].probability,places=12)
        self.assertEqual(self.client.get('/high-risk.csv').status_code,200)

    def test_bad_structure(self):
        f=Path(self.tmp.name)/'broken.csv'; pd.read_csv(system.ROOT/'data/incoming/batch_01.csv').head(10).drop(columns='hotel').to_csv(f,index=False)
        self.assertEqual(system.process(f,'2016-11-01','2017-01-01')['status'],'rejected'); self.assertEqual(system.snapshot()['history'],[])

    def test_missing_labels(self):
        f=Path(self.tmp.name)/'unlabelled.csv'; pd.read_csv(system.ROOT/'data/incoming/batch_01.csv').head(30).drop(columns='is_canceled').to_csv(f,index=False)
        self.assertEqual(system.process(f,'2016-11-01','2017-01-01')['status'],'accepted'); h=system.snapshot()['history'][0]; self.assertIsNone(h['actual']); self.assertIsNone(h['metrics']['roc_auc']); self.assertGreater(h['count'],0)
