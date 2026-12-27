"""Tests for ERA5 request configuration and planning."""

from datetime import date, datetime
import unittest

from mini_pangu.era5 import (
    DEFAULT_PRESSURE_LEVELS,
    DEFAULT_TIMES,
    DEFAULT_VARIABLES,
    ERA5_DATASET,
    ERA5DailyRequest,
    ERA5RequestConfig,
    plan_era5_requests,
)


class TestERA5RequestConfig(unittest.TestCase):

    def setUp(self):
        self.config = ERA5RequestConfig(
            start_date=date(2020, 1, 1),
            end_date=date(2020, 1, 3),
        )

    def test_default_variables(self):
        self.assertEqual(self.config.variables, DEFAULT_VARIABLES)

    def test_default_pressure_levels(self):
        self.assertEqual(
            self.config.pressure_levels,
            DEFAULT_PRESSURE_LEVELS,
        )

    def test_default_analysis_times(self):
        self.assertEqual(self.config.times, DEFAULT_TIMES)

    def test_number_of_days_is_inclusive(self):
        self.assertEqual(self.config.number_of_days, 3)

    def test_number_of_time_steps(self):
        self.assertEqual(self.config.number_of_time_steps, 12)

    def test_default_global_grid_spacing(self):
        self.assertEqual(self.config.grid, (2.0, 2.0))

    def test_daily_request_count(self):
        self.assertEqual(len(plan_era5_requests(self.config)), 3)

    def test_daily_request_dates(self):
        requests = plan_era5_requests(self.config)
        self.assertEqual(
            [item.request_date for item in requests],
            [
                date(2020, 1, 1),
                date(2020, 1, 2),
                date(2020, 1, 3),
            ],
        )

    def test_single_day_range(self):
        config = ERA5RequestConfig(
            start_date=date(2020, 1, 1),
            end_date=date(2020, 1, 1),
        )
        self.assertEqual(len(plan_era5_requests(config)), 1)

    def test_invalid_date_order(self):
        with self.assertRaises(ValueError):
            ERA5RequestConfig(
                start_date=date(2020, 1, 2),
                end_date=date(2020, 1, 1),
            )

    def test_datetime_is_not_accepted_as_date(self):
        with self.assertRaises(TypeError):
            ERA5RequestConfig(
                start_date=datetime(2020, 1, 1),
                end_date=date(2020, 1, 2),
            )

    def test_unsupported_variable(self):
        with self.assertRaises(ValueError):
            ERA5RequestConfig(
                start_date=date(2020, 1, 1),
                end_date=date(2020, 1, 1),
                variables=("temperature", "unknown_variable"),
            )

    def test_duplicate_variables(self):
        with self.assertRaises(ValueError):
            ERA5RequestConfig(
                start_date=date(2020, 1, 1),
                end_date=date(2020, 1, 1),
                variables=("temperature", "temperature"),
            )

    def test_unsupported_pressure_level(self):
        with self.assertRaises(ValueError):
            ERA5RequestConfig(
                start_date=date(2020, 1, 1),
                end_date=date(2020, 1, 1),
                pressure_levels=(500, 1234),
            )

    def test_boolean_pressure_level_is_rejected(self):
        with self.assertRaises(ValueError):
            ERA5RequestConfig(
                start_date=date(2020, 1, 1),
                end_date=date(2020, 1, 1),
                pressure_levels=(True,),
            )

    def test_duplicate_pressure_levels(self):
        with self.assertRaises(ValueError):
            ERA5RequestConfig(
                start_date=date(2020, 1, 1),
                end_date=date(2020, 1, 1),
                pressure_levels=(500, 500),
            )

    def test_invalid_analysis_time(self):
        with self.assertRaises(ValueError):
            ERA5RequestConfig(
                start_date=date(2020, 1, 1),
                end_date=date(2020, 1, 1),
                times=("25:00",),
            )

    def test_subhourly_analysis_time_is_rejected(self):
        with self.assertRaises(ValueError):
            ERA5RequestConfig(
                start_date=date(2020, 1, 1),
                end_date=date(2020, 1, 1),
                times=("00:15",),
            )

    def test_duplicate_analysis_times(self):
        with self.assertRaises(ValueError):
            ERA5RequestConfig(
                start_date=date(2020, 1, 1),
                end_date=date(2020, 1, 1),
                times=("00:00", "00:00"),
            )

    def test_invalid_grid(self):
        with self.assertRaises(ValueError):
            ERA5RequestConfig(
                start_date=date(2020, 1, 1),
                end_date=date(2020, 1, 1),
                grid=(0, 2),
            )

    def test_unsupported_output_format(self):
        with self.assertRaises(ValueError):
            ERA5RequestConfig(
                start_date=date(2020, 1, 1),
                end_date=date(2020, 1, 1),
                data_format="grib",
            )

    def test_request_plan_requires_config(self):
        with self.assertRaises(TypeError):
            plan_era5_requests("not a config")


class TestERA5DailyRequest(unittest.TestCase):

    def setUp(self):
        self.request = ERA5DailyRequest(
            request_date=date(2020, 2, 3),
            variables=DEFAULT_VARIABLES,
            pressure_levels=DEFAULT_PRESSURE_LEVELS,
            times=DEFAULT_TIMES,
            grid=(2.0, 2.0),
        )

    def make_request(self, **overrides):
        values = {
            "request_date": date(2020, 2, 3),
            "variables": DEFAULT_VARIABLES,
            "pressure_levels": DEFAULT_PRESSURE_LEVELS,
            "times": DEFAULT_TIMES,
            "grid": (2.0, 2.0),
        }
        values.update(overrides)
        return ERA5DailyRequest(**values)

    def test_rejects_empty_variables(self):
        with self.assertRaises(ValueError):
            self.make_request(variables=())

    def test_rejects_non_string_variables(self):
        with self.assertRaises(ValueError):
            self.make_request(variables=("t", 123))

    def test_rejects_unsupported_variable(self):
        with self.assertRaises(ValueError):
            self.make_request(variables=("unknown_variable",))

    def test_rejects_duplicate_variables(self):
        with self.assertRaises(ValueError):
            self.make_request(variables=("t", "t"))

    def test_rejects_empty_pressure_levels(self):
        with self.assertRaises(ValueError):
            self.make_request(pressure_levels=())

    def test_rejects_non_integer_pressure_levels(self):
        with self.assertRaises(ValueError):
            self.make_request(pressure_levels=(500.0,))

    def test_rejects_boolean_pressure_levels(self):
        with self.assertRaises(ValueError):
            self.make_request(pressure_levels=(True,))

    def test_rejects_unsupported_pressure_level(self):
        with self.assertRaises(ValueError):
            self.make_request(pressure_levels=(1234,))

    def test_rejects_duplicate_pressure_levels(self):
        with self.assertRaises(ValueError):
            self.make_request(pressure_levels=(500, 500))

    def test_rejects_invalid_grid(self):
        with self.assertRaises(ValueError):
            self.make_request(grid=(0, 2))

    def test_rejects_non_numeric_grid_spacing(self):
        with self.assertRaises(ValueError):
            self.make_request(grid=("north", 2))

    def test_rejects_datetime_as_request_date(self):
        with self.assertRaises(TypeError):
            self.make_request(request_date=datetime(2020, 2, 3))

    def test_rejects_unsupported_data_format(self):
        with self.assertRaises(ValueError):
            self.make_request(data_format="grib")

    def test_rejects_unsupported_download_format(self):
        with self.assertRaises(ValueError):
            self.make_request(download_format="zip")

    def test_normalizes_request_fields_to_tuples(self):
        request = self.make_request(
            variables=list(DEFAULT_VARIABLES),
            pressure_levels=list(DEFAULT_PRESSURE_LEVELS),
            times=list(DEFAULT_TIMES),
            grid=[2.0, 2.0],
        )

        self.assertIsInstance(request.variables, tuple)
        self.assertIsInstance(request.pressure_levels, tuple)
        self.assertIsInstance(request.times, tuple)
        self.assertIsInstance(request.grid, tuple)

    def test_filename(self):
        self.assertEqual(
            self.request.filename,
            "era5_pressure_levels_20200203.nc",
        )

    def test_cds_request_contains_all_variables(self):
        payload = self.request.to_cds_api_request()
        self.assertEqual(payload["variable"], list(DEFAULT_VARIABLES))

    def test_cds_request_contains_pressure_levels(self):
        payload = self.request.to_cds_api_request()
        self.assertEqual(payload["pressure_level"], ["500", "700", "850"])

    def test_cds_request_contains_daily_date(self):
        payload = self.request.to_cds_api_request()
        self.assertEqual(payload["year"], ["2020"])
        self.assertEqual(payload["month"], ["02"])
        self.assertEqual(payload["day"], ["03"])

    def test_cds_request_contains_times(self):
        payload = self.request.to_cds_api_request()
        self.assertEqual(payload["time"], list(DEFAULT_TIMES))

    def test_cds_request_uses_global_grid_spacing(self):
        payload = self.request.to_cds_api_request()
        self.assertEqual(payload["grid"], [2.0, 2.0])
        self.assertNotIn("area", payload)

    def test_cds_request_format(self):
        payload = self.request.to_cds_api_request()
        self.assertEqual(payload["data_format"], "netcdf")
        self.assertEqual(payload["download_format"], "unarchived")
        self.assertEqual(payload["product_type"], ["reanalysis"])

    def test_dataset_identifier(self):
        self.assertEqual(
            ERA5_DATASET,
            "reanalysis-era5-pressure-levels",
        )


if __name__ == "__main__":
    unittest.main()
