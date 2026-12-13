"""World3 wrapper + backtest scoring against OWID world series.

Observed world series (data/owid_world.csv: population from OWID, GDP from World Bank, CO2 from NOAA):
  population  <-> World3 pop
  gdp (World Bank NY.GDP.MKTP.KD, constant 2015 US$) <-> World3 io (industrial output)  [proxy, see README]
  co2_excess_ppm (NOAA Mauna Loa annual mean - 280 ppm) <-> World3 ppol (persistent pollution stock) [proxy, see README]
Both sides are indexed to their own 1970 value, so we compare growth paths, not units.
"""
from pathlib import Path
import numpy as np, pandas as pd
from pyworld3 import World3

ROOT = Path(__file__).resolve().parents[1]
DT = 0.5
SERIES = {"population": "pop", "gdp": "io", "co2_excess_ppm": "ppol"}
TRAIN = (1971, 2000)    # calibration window (1970 is the index base)
VAL = (2001, 2010)
TEST = (2011, 2023)     # never used for calibration or selection

# Tunable constants: (default, low, high). "1" policy variants are copied to "2" so one value
# governs the whole run (pyworld3 switches to the "2" variant at pyear=1975 by default).
PARAMS = {
    "len":    (28,     20,    40),     # life expectancy normal (yr)
    "dcfsn":  (4.0,    2.5,   5.0),    # desired completed family size normal
    "mtfn":   (12,     8,     16),     # maximum total fertility normal
    "icor1":  (3.0,    2.0,   4.5),    # industrial capital-output ratio
    "alic1":  (14,     10,    20),     # average lifetime of industrial capital (yr)
    "fioac1": (0.43,   0.30,  0.55),   # fraction of industrial output to consumption
    "ppgf1":  (1.0,    0.5,   2.0),    # persistent pollution generation factor
    "pptd1":  (20,     10,    40),     # persistent pollution transmission delay (yr)
    "nruf1":  (1.0,    0.5,   1.5),    # resource usage factor
}


def observed():
    d = pd.read_csv(ROOT / "data" / "owid_world.csv").set_index("year")
    return {k: d[k] / d.loc[1970, k] for k in SERIES}


def run(params=None, year_max=2024):
    p = {k: v[0] for k, v in PARAMS.items()}
    p.update(params or {})
    kw = dict(p)
    for k in ("icor", "alic", "fioac", "ppgf", "pptd", "nruf"):
        kw[k + "2"] = kw[k + "1"]
    w = World3(year_min=1900, year_max=year_max, dt=DT)
    w.init_world3_constants(**kw)
    w.init_world3_variables(); w.set_world3_table_functions(); w.set_world3_delay_functions()
    with np.errstate(all="ignore"):
        w.run_world3(fast=False)
    years = np.arange(1900, year_max + DT / 2, DT)
    out = {}
    for k, attr in SERIES.items():
        s = pd.Series(getattr(w, attr), index=years)
        s = s[s.index == s.index.astype(int)]
        s.index = s.index.astype(int)
        out[k] = s / s.loc[1970]
    return out


def mape(pred, obs, window):
    res = {}
    for k in SERIES:
        o = obs[k].loc[window[0]:window[1]].dropna()
        p = pred[k].reindex(o.index)
        e = (np.abs(p - o) / np.abs(o)).mean() * 100
        res[k] = float(e) if np.isfinite(e) else 1e3
    res["mean"] = float(np.mean([res[k] for k in SERIES]))
    return res


def score(params, obs):
    pred = run(params)
    return {w: mape(pred, obs, rng) for w, rng in (("train", TRAIN), ("val", VAL), ("test", TEST))}, pred
