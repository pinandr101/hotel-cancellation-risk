import unittest
import numpy as np
import pandas as pd
from src.validation.quality import check_quality, label_mask, psi
from src.validation.evaluate import choose_threshold
from src.features.features import clean_data, arrival_dates


class ValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.schema = pd.read_csv('data/initial/initial.csv')
        cls.reference, _ = clean_data(cls.schema[arrival_dates(cls.schema) < '2016-07-01'], True)
        cls.batch = pd.read_csv('data/incoming/batch_01.csv').head(300)

    def check(self, data, periods=()):
        return check_quality(data, self.schema, self.reference, '2016-11-01', '2017-01-01', periods)

    def test_structure_and_dates(self):
        for data in [self.batch.drop(columns='hotel'), self.batch.assign(arrival_date_day_of_month=99)]:
            out, rep = self.check(data)
            self.assertFalse(rep['ok']); self.assertTrue(out.empty)
        self.assertFalse(self.check(self.batch, [('2016-10-01','2016-12-01')])[1]['ok'])

    def test_row_errors_and_unknown(self):
        data = self.batch.copy(); i,j,k = data.index[:3]
        data.loc[i,'lead_time'] = -1; data.loc[j,'adr'] = -1; data.loc[k,'deposit_type'] = 'INVALID'
        out, rep = self.check(data)
        self.assertTrue(rep['ok']); self.assertNotIn(i,out.index); self.assertNotIn(j,out.index)
        self.assertEqual(out.loc[k,'deposit_type'],'Other')
        for key in ['DQ-05','DQ-06','DQ-08']: self.assertGreater(rep['checks'][key]['violations'],0)

    def test_integer_guests_nights_and_missing(self):
        data = self.batch.copy(); i,j,k = data.index[:3]
        data['adults'] = data.adults.astype(float)
        data.loc[i,'adults'] = 1.5
        data.loc[j,'stays_in_week_nights'] = 61
        data.loc[k,'hotel'] = 'INVALID'
        data.loc[data.index[20:50],'country'] = None
        out, rep = self.check(data)
        for idx in [i,j,k]: self.assertNotIn(idx,out.index)
        for key in ['DQ-03','DQ-04','DQ-07','DQ-09']:
            self.assertGreater(rep['checks'][key]['violations'],0)

    def test_duplicates_warning_not_removal(self):
        data = pd.concat([self.batch.iloc[[10]]]*10, ignore_index=True)
        out, rep = self.check(data)
        self.assertTrue(rep['ok']); self.assertEqual(len(out),len(data))
        self.assertEqual(rep['checks']['DQ-10']['violations'],1)

    def test_delayed_labels(self):
        data = self.batch.copy(); data.loc[data.index[0],'is_canceled'] = 9
        out, _ = self.check(data); self.assertIn(data.index[0],out.index)
        self.assertFalse(label_mask(out).loc[data.index[0]])
        no_label, rep = self.check(data.drop(columns='is_canceled'))
        self.assertTrue(rep['ok']); self.assertEqual(len(out),len(no_label)); self.assertFalse(label_mask(no_label).any())

    def test_psi(self):
        a=pd.Series([0]*50+[1]*50); b=pd.Series([0]*99+[1]); self.assertAlmostEqual(psi(a,a),0); self.assertGreater(psi(a,b),.2)
        self.assertAlmostEqual(psi(a,a,True),0)

    def test_thresholds(self):
        y=np.array([0,0,0,0,1,1,1,1]); p=np.array([.01,.03,.10,.20,.30,.40,.60,.80])
        lo,hi,g=choose_threshold(y,p); self.assertLess(lo,hi)
        self.assertGreaterEqual(g.loc[g.threshold==hi,'precision'].iloc[0],.5)
        self.assertLessEqual(g.loc[g.threshold==lo,'share'].iloc[0],.7)

if __name__=='__main__': unittest.main()
