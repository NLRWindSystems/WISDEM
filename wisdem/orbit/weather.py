"""Weather for the installation of offshore wind farms.

ORBIT delays installation tasks until wind and waves are below the limits of the vessels for long enough.  The result
depends on the years of the weather data, by 2 to 16% of the installation cost (standard deviation over 31 starting
years at two sites).  An average of all years, hour by hour, has neither storms nor calm periods, and underestimates
the delays.  ``typical_year`` therefore selects real months:  for each month of the year the one of all years whose
working windows are closest to the average.  This is the idea of a typical meteorological year, with the time that
vessels can work as the criterion.
"""

import os
from functools import lru_cache

import numpy as np
import pandas as pd

COLUMNS = ["windspeed", "waveheight"]

# Weather of the library of WOMBAT, the same as for operation and maintenance
DEFAULT_FIXED = "era5_40.0N_72.5W_1990_2020.pqt"
DEFAULT_FLOATING = "era5_41.0N_125.0W_1989_2019.pqt"

# Limits of wave height (m) and wind speed (m/s) of cable, heavy lift and towing vessels in the library of ORBIT
LIMITS = ((2.0, 25.0), (2.5, 15.0), (3.0, 15.0))

# Shortest length of a window, h
WINDOWS = (1, 6, 12, 24, 48)


def working_time(windspeed, waveheight):
    """Share of the hours in working windows, for all combinations of LIMITS and WINDOWS."""
    shares = []
    for wave, wind in LIMITS:
        change = np.diff(np.r_[0, ((waveheight <= wave) & (windspeed <= wind)).astype(int), 0])
        length = np.flatnonzero(change == -1) - np.flatnonzero(change == 1)
        shares += [length[length >= window].sum() / len(windspeed) for window in WINDOWS]
    return np.array(shares)


def load_weather(filename):
    """Complete years of hourly weather, without February 29.

    Parameters
    ----------
    filename : str
        Path to a csv or parquet file with the columns datetime, windspeed (m/s), and waveheight (m), or the name of a
        file in the weather library of WOMBAT.

    Returns
    -------
    pd.DataFrame
        The columns windspeed and waveheight, with the index levels year, month, and hour of the year.
    """
    if not os.path.isfile(filename):
        from wombat.core.library import DEFAULT_DATA

        in_library = os.path.join(DEFAULT_DATA, "weather", filename)
        if not os.path.isfile(in_library):
            raise FileNotFoundError(f"The weather file {filename} exists neither here nor in the library of WOMBAT.")
        filename = in_library
    weather = pd.read_csv(filename) if str(filename).endswith(".csv") else pd.read_parquet(filename).reset_index()
    missing = {"datetime", *COLUMNS} - set(weather.columns)
    if missing:
        raise ValueError(f"The weather file {filename} has no columns {sorted(missing)}.")
    date = pd.to_datetime(weather["datetime"])
    keep = ~((date.dt.month == 2) & (date.dt.day == 29)).to_numpy()
    weather, date = weather.loc[keep, COLUMNS].astype(float), date[keep]
    hour = weather.groupby(date.dt.year.to_numpy()).cumcount().to_numpy()
    weather.index = pd.MultiIndex.from_arrays([date.dt.year, date.dt.month, hour], names=["year", "month", "hour"])
    complete = weather.groupby(level="year").size() == 8760
    if not complete.any():
        raise ValueError(f"The weather file {filename} has no complete year of hourly data.")
    return weather[complete.reindex(weather.index.get_level_values("year")).to_numpy()]


def typical_year(weather):
    """Year of twelve real months that are closest to the average of their working windows.

    Parameters
    ----------
    weather : pd.DataFrame
        Result of ``load_weather``.

    Returns
    -------
    pd.DataFrame
        One year of the columns windspeed and waveheight.
    list[int]
        The year of each month.
    """
    months, years = [], []
    for _, month in weather.groupby(level="month"):
        groups = dict(list(month.groupby(level="year")))
        shares = np.array([working_time(g["windspeed"].to_numpy(), g["waveheight"].to_numpy()) for g in groups.values()])
        best = list(groups)[np.argmin(((shares - shares.mean(axis=0)) ** 2).sum(axis=1))]
        months.append(groups[best])
        years.append(int(best))
    return pd.concat(months), years


@lru_cache(maxsize=8)
def installation_weather(filename, series="typical", start_month=4, length=12):
    """Weather in the format of ORBIT.

    Parameters
    ----------
    filename : str
        See ``load_weather``.
    series : str
        "typical" repeats the typical year, and "historical" has the years in their order.
    start_month : int
        Month in which the installation begins.
    length : int
        Number of years, for which the data repeat.

    Returns
    -------
    pd.DataFrame
        The columns datetime, windspeed, and waveheight.
    """
    if series not in ("typical", "historical"):
        raise ValueError(f"The weather series is either typical or historical, and not {series}.")
    if not 1 <= start_month <= 12:
        raise ValueError(f"The month of the start must be from 1 to 12, and not {start_month}.")
    weather = load_weather(filename)
    first = 2001 if series == "typical" else int(weather.index[0][0])
    if series == "typical":
        weather = typical_year(weather)[0]
    values = np.tile(weather.to_numpy(), (-(-length * 8760 // len(weather)), 1))
    # The index is without leap days as well, so that every month has its own weather
    date = pd.date_range(f"{first}-01-01", f"{first + length - 1}-12-31 23:00", freq="h")
    date = date[~((date.month == 2) & (date.day == 29))]
    result = pd.DataFrame(values[: len(date)], columns=COLUMNS)
    result.insert(0, "datetime", date)
    return result[date >= pd.Timestamp(first, start_month, 1)].reset_index(drop=True)
