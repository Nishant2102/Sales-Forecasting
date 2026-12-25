import unittest
import pandas as pd
from forecast import SAMPLE, train, forecast


class TestForecast(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model, cls.cutoff, cls.scores = train()
        cls.rows = pd.read_csv(SAMPLE)

    def test_predicts_from_inputs(self):
        a = forecast(self.model, self.cutoff, self.rows)
        b = forecast(self.model, self.cutoff, self.rows.assign(onpromotion=0))
        self.assertEqual(len(a), len(self.rows))
        self.assertFalse(a.equals(b))
        self.assertTrue(a.predicted_sales.ge(0).all())

    def test_dates(self):
        result = forecast(self.model, self.cutoff, self.rows.iloc[:1].assign(date="2017-09-02"))
        self.assertEqual(str(result.date.iloc[0].date()), "2017-09-02")

    def test_invalid(self):
        for rows in [self.rows.assign(year=2010), self.rows.assign(day=1),
                     self.rows.assign(oil_prices=-1), self.rows.drop(columns="onpromotion")]:
            with self.assertRaises(ValueError):
                forecast(self.model, self.cutoff, rows)
