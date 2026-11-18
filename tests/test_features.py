"""Быстрые инварианты без обучения на новых порциях."""
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from src.features.features import add_features, clean_data, arrival_dates
from src.models.train import date_folds


class FeatureTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data=pd.read_csv('data/initial/initial.csv').sample(n=120, random_state=42).sort_index()

    def test_no_leakage_columns(self):
        prepared=add_features(self.data)
        for field in ('reservation_status','reservation_status_date','assigned_room_type',
                      'booking_changes','arrival_date_year','is_canceled'):
            self.assertNotIn(field,prepared)

    def test_determinism(self):
        pd.testing.assert_frame_equal(add_features(self.data),add_features(self.data))

    def test_cv_does_not_split_same_date(self):
        dates=arrival_dates(self.data).sort_values().reset_index(drop=True)
        for tr,va in date_folds(dates):
            self.assertTrue(set(dates.iloc[tr]).isdisjoint(set(dates.iloc[va])))

    def test_cleaning_repeatable(self):
        a,ra=clean_data(self.data,require_target=True)
        b,rb=clean_data(self.data,require_target=True)
        self.assertEqual(ra,rb)
        pd.testing.assert_frame_equal(a,b)


if __name__=='__main__': unittest.main()
