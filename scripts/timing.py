"""Follow-up 2 (31 Dec 2026): re-score every saved parameter set with World3 read at mid-year
(t + 0.5, indexed to mid-1970) instead of 1 January (t + 0.0, as in w3.py). No recalibration, no model calls.
Writes results/v3/timing_runs.csv, timing_summary.json."""
import json
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from pyworld3 import World3
from w3 import ROOT, PARAMS, SERIES, TRAIN, VAL, TEST, DT, observed, mape

OUT = ROOT / "results" / "v3"; OUT.mkdir(parents=True, exist_ok=True)
RES = ROOT / "results"; V2 = RES / "v2"
OBS = observed()
TREND_TEST = 9.25


def run_both(params, year_max=2025):
    """One World3 run; returns {offset: {series: indexed annual series}} for offsets 0.0 and 0.5."""
    p = {k: v[0] for k, v in PARAMS.items()}; p.update(params or {})
    kw = dict(p)
    for k in ("icor", "alic", "fioac", "ppgf", "pptd", "nruf"):
        kw[k + "2"] = kw[k + "1"]
    w = World3(year_min=1900, year_max=year_max, dt=DT)
    w.init_world3_constants(**kw)
    w.init_world3_variables(); w.set_world3_table_functions(); w.set_world3_delay_functions()
    with np.errstate(all="ignore"):
        w.run_world3(fast=False)
    years = np.asarray(w.time)
    assert np.allclose(years, np.arange(1900, year_max + DT / 2, DT)), "time grid differs from w3.py's assumption"
    out = {}
    for off in (0.0, 0.5):
        o = {}
        for k, attr in SERIES.items():
            s = pd.Series(np.asarray(getattr(w, attr)), index=years)
            s = s[np.isclose(s.index - off, np.round(s.index - off))]
            s.index = np.round(s.index - off).astype(int)
            o[k] = s / s.loc[1970]
        out[off] = o
    return out


def scores(pred):
    return {w: mape(pred, OBS, r) for w, r in (("train", TRAIN), ("val", VAL), ("test", TEST))}


sets = [("World3 standard run", 0, {})]
for name, f in (("13 Dec Optuna-45", "optuna_45.json"), ("13 Dec Optuna-300", "optuna_300.json"), ("13 Dec agent", "agent.json")):
    sets.append((name, 0, json.load(open(RES / f))["params"]))
for s in range(10):
    d = json.load(open(V2 / f"optuna_seed{s}.json"))["best"]
    sets += [("optuna-45", s, d["45"]["params"]), ("optuna-300", s, d["300"]["params"])]
    sets.append(("random-45", s, json.load(open(V2 / f"random_seed{s}.json"))["best"]["45"]["params"]))
for i in range(1, 6):
    sets.append(("agent-45 (new runs)", i, json.load(open(V2 / f"agent_run{i}.json"))["params"]))

rows = []
for m, r, p in sets:
    both = run_both(p)
    for off, pred in both.items():
        sc = scores(pred)
        rows.append(dict(method=m, run=r, reading="mid-year" if off else "1 January", train=sc["train"]["mean"], test=sc["test"]["mean"],
                         **{f"test_{k}": sc["test"][k] for k in SERIES}))
df = pd.DataFrame(rows).round(3)
df.to_csv(OUT / "timing_runs.csv", index=False)

# check: the 1 January reading must reproduce the saved numbers
saved = pd.read_csv(V2 / "seeds_runs.csv")
jan = df[df.reading == "1 January"].merge(saved[["method", "run", "test"]], on=["method", "run"], suffixes=("", "_saved"))
repro = float((jan.test - jan.test_saved).abs().max())

summ, verdict = {}, {}
for rd, g in df.groupby("reading"):
    med = g.groupby("method", sort=False).test.median().round(2).to_dict()
    cal = g[g.method.isin(["optuna-45", "optuna-300", "random-45", "agent-45 (new runs)"])]
    rho = float(spearmanr(cal.train, cal.test)[0])
    ag = g[g.method == "agent-45 (new runs)"].test.median()
    verdict[rd] = {"1_agent_result_was_luck": bool(ag > med["optuna-300"] + 3),
                   "2_agent_no_better_than_random": bool(ag >= med["random-45"]),
                   "3_fit_doesnt_transfer": bool(rho <= 0),
                   "4_world3_loses_to_trend": bool((cal.test > 9.2).all())}
    summ[rd] = dict(test_median=med, spearman=round(rho, 3), min_calibrated_test=round(float(cal.test.min()), 2))
moves = {m: round(summ["mid-year"]["test_median"][m] - summ["1 January"]["test_median"][m], 2) for m in summ["1 January"]["test_median"]}
dec = df[df.method.str.startswith("13 Dec") | (df.method == "World3 standard run")]
cols = ["train", "test", "test_population", "test_gdp", "test_co2_excess_ppm"]
a = dec[dec.reading == "1 January"].set_index("method")[cols]; b = dec[dec.reading == "mid-year"].set_index("method")[cols]
dec_move = (b - a).round(2)
fail = {"1_median_moves_over_1pt": bool(max(abs(v) for v in moves.values()) > 1.0),
        "2_a_24dec_verdict_flips": verdict["1 January"] != verdict["mid-year"],
        "3_13dec_number_moves_over_1pt": bool(dec_move.abs().values.max() > 1.0)}
out = dict(reproduces_saved_max_abs_diff=round(repro, 4), summary=summ, median_moves=moves, verdicts=verdict,
           dec13_moves=dec_move.to_dict(orient="index"), dec13_midyear=b.round(2).to_dict(orient="index"), failure_lines=fail)
json.dump(out, open(OUT / "timing_summary.json", "w"), indent=1)
print(json.dumps(out, indent=1))
