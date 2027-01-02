import io
import os
import unittest
import tempfile
import contextlib

import numpy as np
import pandas as pd
import numpy.testing as npt
import openmdao.api as om

from wisdem.orbit.weather import load_weather, typical_year, working_time, installation_weather
from wisdem.orbit.orbit_api import Orbit


class TestProjectCosts(unittest.TestCase):
    def run_orbit(self, **values):
        p = om.Problem(reports=False)
        p.model.add_subsystem("bos", Orbit(floating=False), promotes=["*"])
        p.setup()
        for k, v in values.items():
            p.set_val(k, v, units="USD")
        with contextlib.redirect_stdout(io.StringIO()):
            p.run_model()
        return p

    def testDevelopment(self):
        """Every development cost increases the project cost by its amount, also the review by the agencies."""
        base = self.run_orbit()
        for k in (
            "boem_review_cost",
            "site_assessment_cost",
            "site_auction_price",
            "construction_plan_cost",
            "installation_plan_cost",
        ):
            p = self.run_orbit(**{k: base.get_val(k, units="USD")[0] + 1e7})
            change = p.get_val("project_capex", units="USD")[0] - base.get_val("project_capex", units="USD")[0]
            npt.assert_allclose(change, 1e7, rtol=1e-6, err_msg=k)


EAST = "era5_40.0N_72.5W_1990_2020.pqt"


class TestWeather(unittest.TestCase):
    def testWorkingTime(self):
        """A window of 5 hours and one of 13 hours in 40 hours."""
        wave, wind = np.full(40, 5.0), np.full(40, 5.0)
        wave[2:7] = wave[20:33] = 1.0
        npt.assert_allclose(working_time(wind, wave), np.tile([18 / 40, 13 / 40, 13 / 40, 0, 0], 3))
        wind[20:33] = 17.0  # only the first vessel works
        npt.assert_allclose(working_time(wind, wave)[:3], [18 / 40, 13 / 40, 13 / 40])
        npt.assert_allclose(working_time(wind, wave)[5:8], [5 / 40, 0, 0])

    def testTypicalYear(self):
        """Every month is a real one, and closer to the average than most years are."""
        weather = load_weather(EAST)
        year, chosen = typical_year(weather)
        self.assertEqual((len(year), len(chosen)), (8760, 12))
        for month, y in enumerate(chosen, start=1):
            npt.assert_array_equal(
                year.xs(month, level="month").to_numpy(), weather.loc[y].xs(month, level="month").to_numpy()
            )
        share = lambda x: working_time(x["windspeed"].to_numpy(), x["waveheight"].to_numpy())
        average = share(weather)
        errors = [np.abs(share(g) - average).max() for _, g in weather.groupby(level="year")]
        self.assertLess(np.abs(share(year) - average).max(), np.median(errors))

    def testSeries(self):
        """Months stay at their place in the calendar, also after the repetition."""
        x = installation_weather(EAST, "typical", 4, 5)
        self.assertEqual(x["datetime"][0], pd.Timestamp(2001, 4, 1))
        self.assertEqual(x["datetime"].iloc[-1], pd.Timestamp(2005, 12, 31, 23))
        year = typical_year(load_weather(EAST))[0]
        for y in (2002, 2004):  # 2004 is a leap year
            july = x[(x["datetime"] >= f"{y}-07-01") & (x["datetime"] < f"{y}-08-01")]
            npt.assert_array_equal(july["waveheight"], year.xs(7, level="month")["waveheight"])
        x = installation_weather(EAST, "historical", 1, 40)
        self.assertEqual(x["datetime"][0], pd.Timestamp(1990, 1, 1))
        self.assertEqual(x["datetime"].iloc[-1], pd.Timestamp(2029, 12, 31, 23))
        with self.assertRaises(ValueError):
            installation_weather(EAST, "average")

    def testFiles(self):
        with tempfile.TemporaryDirectory() as folder:
            name = os.path.join(folder, "weather.csv")
            date = pd.date_range("2003-07-01", "2005-06-30 23:00", freq="h")
            table = pd.DataFrame(dict(datetime=date, windspeed=5.0, waveheight=1.0))
            table.to_csv(name, index=False)
            self.assertEqual(set(load_weather(name).index.get_level_values("year")), {2004})
            table.drop(columns="waveheight").to_csv(name, index=False)
            with self.assertRaisesRegex(ValueError, "waveheight"):
                load_weather(name)
            table[:100].to_csv(name, index=False)
            with self.assertRaisesRegex(ValueError, "complete year"):
                load_weather(name)
        with self.assertRaises(FileNotFoundError):
            load_weather("nowhere.csv")

    def testInstallation(self):
        """Weather delays the installation, and less so if it begins in the summer."""
        cost, hours = [], []
        for options in (dict(weather_file="none"), dict(start_month=7), dict(weather_file=EAST, start_month=1)):
            p = om.Problem(reports=False)
            p.model.add_subsystem("bos", Orbit(floating=False, quiet=True, **options), promotes=["*"])
            p.setup()
            p.set_val("site_depth", 35.0)
            p.run_model()
            cost.append(p.get_val("installation_capex")[0])
            hours.append(p.get_val("installation_time")[0])
        self.assertLess(cost[0], cost[1])
        self.assertLess(cost[1], cost[2])
        self.assertLess(hours[0], hours[2])


if __name__ == "__main__":
    unittest.main()
