"""Calibrators. All of them see ONLY the 1971-2000 fit error (mean MAPE over the 3 indexed series).
usage: calibrate.py optuna N      -> results/optuna_N.json
       calibrate.py agent ROUNDS  -> results/agent.json (Claude Haiku proposes 3 parameter sets per round)
       calibrate.py arima         -> results/arima.json
"""
import json, os, subprocess, sys, time
import numpy as np, pandas as pd
from w3 import ROOT, PARAMS, SERIES, TRAIN, VAL, TEST, observed, score, run, mape

OBS = observed()
RES = ROOT / "results"


def train_err(p):
    return mape(run(p), OBS, TRAIN)["mean"]


def do_optuna(n):
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    st = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=0))
    st.enqueue_trial({k: v[0] for k, v in PARAMS.items()})
    st.optimize(lambda t: train_err({k: t.suggest_float(k, lo, hi) for k, (_, lo, hi) in PARAMS.items()}), n_trials=n)
    best = st.best_params
    s, _ = score(best, OBS)
    json.dump(dict(method=f"optuna_{n}", evaluations=n, params=best, scores=s), open(RES / f"optuna_{n}.json", "w"), indent=1)
    print(n, s)


AGENT_SYS = ("You are calibrating the World3 system-dynamics model (Meadows et al., pyworld3) against history. "
             "Output only JSON.")
AGENT_TPL = """We backtest World3 on three world series, each indexed to 1970 = 1.0, using ONLY 1971-2000 for calibration:
- population  vs World3 pop
- world GDP (constant $) vs World3 io (industrial output), as a proxy
- excess atmospheric CO2 (Mauna Loa ppm minus 280) vs World3 ppol (persistent pollution stock), as a proxy
Error = mean absolute percentage error (MAPE) over 1971-2000, averaged over the three series. Lower is better.

Tunable constants (name: default, allowed range, meaning):
{params}

Evaluated so far (best first, at most 12 shown):
{history}

Propose 3 NEW parameter sets that you expect to lower the error. Reason about which feedback loops
(population/fertility, capital investment, pollution generation and absorption, resources) drive each series' error.
Reply with JSON only:
{{"reasoning": "<2-3 sentences naming the loops you are changing and why>",
  "candidates": [{{<name>: <value>, ...}}, {{...}}, {{...}}]}}
Every candidate must give all {n} constants, inside the allowed ranges."""

MEANING = {"len": "life expectancy normal (yr)", "dcfsn": "desired completed family size normal",
           "mtfn": "maximum total fertility normal", "icor1": "industrial capital-output ratio",
           "alic1": "average lifetime of industrial capital (yr)", "fioac1": "fraction of industrial output to consumption",
           "ppgf1": "persistent pollution generation factor", "pptd1": "pollution transmission delay (yr)",
           "nruf1": "nonrenewable resource usage factor"}


def ask(prompt):
    for attempt in range(3):
        try:
            p = subprocess.run(["claude", "-p", "--model", "haiku", "--tools", "", "--strict-mcp-config", "--setting-sources", "",
                                "--no-session-persistence", "--output-format", "json", "--system-prompt", AGENT_SYS],
                               input=prompt, capture_output=True, text=True, timeout=900,
                               env=dict(os.environ, MAX_THINKING_TOKENS="0"), cwd=str(RES))
            d = json.loads(p.stdout)
            t = d["result"]
            return json.loads(t[t.find("{"): t.rfind("}") + 1]), d.get("total_cost_usd", 0)
        except Exception as e:
            print("retry", attempt, repr(e)[:200], file=sys.stderr); time.sleep(20)
    return None, 0


def clip(c):
    out = {}
    for k, (d, lo, hi) in PARAMS.items():
        try:
            out[k] = float(np.clip(float(c.get(k, d)), lo, hi))
        except Exception:
            out[k] = d
    return out


def do_agent(rounds, out=None):
    hist = [dict(params={k: v[0] for k, v in PARAMS.items()}, train=train_err({}), round=0, note="default")]
    log, cost = [], 0.0
    ptxt = "\n".join(f"- {k}: {d}, [{lo}, {hi}], {MEANING[k]}" for k, (d, lo, hi) in PARAMS.items())
    for r in range(1, rounds + 1):
        top = sorted(hist, key=lambda h: h["train"])[:12]
        htxt = "\n".join(json.dumps({**{k: round(v, 3) for k, v in h["params"].items()}, "train_MAPE": round(h["train"], 2)}) for h in top)
        j, c = ask(AGENT_TPL.format(params=ptxt, history=htxt, n=len(PARAMS)))
        cost += c
        if not j:
            continue
        for cand in j.get("candidates", [])[:3]:
            p = clip(cand)
            hist.append(dict(params=p, train=train_err(p), round=r))
        log.append(dict(round=r, reasoning=j.get("reasoning", ""), best_so_far=min(h["train"] for h in hist)))
        print(r, log[-1], file=sys.stderr, flush=True)
    best = min(hist, key=lambda h: h["train"])
    s, _ = score(best["params"], OBS)
    json.dump(dict(method="agent_haiku", evaluations=len(hist) - 1, calls=rounds, cost_usd=round(cost, 4),
                   params=best["params"], scores=s, log=log, history=hist), open(out or RES / "agent.json", "w"), indent=1)
    print(s)


def do_arima():
    from statsmodels.tsa.arima.model import ARIMA
    preds, scores = {}, {}
    for k in SERIES:
        y = np.log(OBS[k].loc[1960:2000].dropna())
        m = ARIMA(y.values, order=(0, 1, 0), trend="t").fit()
        f = np.exp(m.forecast(2024 - 2000))
        s = pd.Series(np.r_[np.exp(y.values), f], index=list(y.index) + list(range(2001, 2025)))
        preds[k] = s
    pred = {k: preds[k] for k in SERIES}
    sc = {w: mape(pred, OBS, rng) for w, rng in (("train", TRAIN), ("val", VAL), ("test", TEST))}
    json.dump(dict(method="log_random_walk_with_drift (ARIMA(0,1,0)+drift, fit 1960-2000)", scores=sc, pred={k: v.to_dict() for k, v in pred.items()}),
              open(RES / "arima.json", "w"), indent=1, default=float)
    print(sc)


if __name__ == "__main__":
    m = sys.argv[1]
    if m == "optuna": do_optuna(int(sys.argv[2]))
    elif m == "agent": do_agent(int(sys.argv[2]))
    elif m == "arima": do_arima()
