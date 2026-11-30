"""Regression checks for target-date boundaries and the provided CSV."""

import unittest

import pandas as pd

from weather_analysis import load_weather, make_examples


class WeatherAnalysisTests(unittest.TestCase):
    def test_2026_target_has_only_2025_weather_features(self):
        dates = pd.date_range("2025-12-20", "2026-01-10", freq="D")
        daily = pd.DataFrame({
            "Date": dates,
            "temp_high": list(range(len(dates))),
            "temp_low": list(range(len(dates))),
            "dew_high": list(range(len(dates))),
            "dew_low": list(range(len(dates))),
            "humidity": [60.0] * len(dates),
            "max_wind": [12.0] * len(dates),
            "pressure": [29.3] * len(dates),
            "precip": [0.0] * len(dates),
        })
        examples, features = make_examples(daily)
        jan_1 = examples.loc[pd.Timestamp("2026-01-01")]
        self.assertEqual(jan_1["target_high"], 12)
        self.assertEqual(jan_1["temp_high_lag1"], 11)
        self.assertEqual(jan_1["temp_high_lag7"], 5)
        self.assertTrue(all("lag" in x or x.startswith("season_") for x in features))
        self.assertEqual(examples.loc[examples.index.year <= 2025].index.max(), pd.Timestamp("2025-12-31"))

    def test_supplied_data_duplicates_are_exact_and_calendar_is_complete(self):
        daily, audit = load_weather()
        self.assertEqual(audit["exact_duplicate_rows"], 31)
        self.assertEqual(audit["missing_calendar_days"], 0)
        self.assertTrue(all(value == 0 for value in audit["missing_model_values"].values()))
        self.assertEqual(audit["past_only_imputed_values"], 3)
        daily = daily.set_index("Date")
        self.assertEqual(daily.loc["2022-06-28", "max_wind"], daily.loc["2022-06-27", "max_wind"])
        self.assertEqual(daily.loc["2022-11-21", "dew_low"], daily.loc["2022-11-20", "dew_low"])


if __name__ == "__main__":
    unittest.main()
