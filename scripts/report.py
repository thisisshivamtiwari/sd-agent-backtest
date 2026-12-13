"""Collect all methods into results/mape_table.csv and draw results/backtest.png."""
import json
from pathlib import Path
import pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from w3 import ROOT, PARAMS, SERIES, observed, run, score

OBS = observed()
R = ROOT / "results"
methods = {"World3 standard run": {}}
extra = {}
for f, name in [("optuna_45.json", "World3 + Optuna (45 evals)"), ("optuna_300.json", "World3 + Optuna (300 evals)"),
                ("agent.json", "World3 + LLM-agent calibrator (45 evals)")]:
    if (R / f).exists():
        d = json.load(open(R / f)); methods[name] = d["params"]; extra[name] = d
rows, preds = [], {}
for name, p in methods.items():
    s, pred = score(p, OBS); preds[name] = pred
    for w in ("train", "val", "test"):
        rows.append(dict(method=name, window=w, **{k: round(v, 2) for k, v in s[w].items()}))
ar = json.load(open(R / "arima.json"))
for w in ("val", "test"):
    rows.append(dict(method="Log random walk with drift (no World3)", window=w, **{k: round(v, 2) for k, v in ar["scores"][w].items()}))
preds["Log random walk with drift (no World3)"] = {k: pd.Series({int(float(y)): v for y, v in d.items()}) for k, d in ar["pred"].items()}
t = pd.DataFrame(rows); t.to_csv(R / "mape_table.csv", index=False)
print(t.to_string(index=False))
pt = pd.DataFrame([dict(method=n, **{k: round(v, 3) for k, v in p.items()}) for n, p in methods.items() if p])
pt.to_csv(R / "calibrated_params.csv", index=False); print(pt.to_string(index=False))

fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
titles = {"population": "Population", "gdp": "World GDP (proxy for World3 industrial output)",
          "co2_excess_ppm": "Excess CO2, ppm above 280 (proxy for World3 pollution)"}
cols = ["#8c8c8c", "#4c72b0", "#55a868", "#c44e52", "#dd8452"]
for ax, k in zip(axes, SERIES):
    o = OBS[k].loc[1970:2024].dropna(); ax.plot(o.index, o.values, "k.", ms=4, label="observed")
    for (n, p), c in zip(preds.items(), cols):
        s = p[k].loc[1970:2024]; ax.plot(s.index, s.values, color=c, lw=1.6, label=n)
    ax.axvspan(1970, 2000, color="#eeeeee", zorder=0); ax.axvline(2010.5, color="#999999", ls=":", lw=1)
    ax.set_title(titles[k], fontsize=9); ax.set_ylabel("index, 1970 = 1"); ax.set_xlim(1968, 2025)
axes[0].text(1971, axes[0].get_ylim()[1] * 0.93, "calibration\n1971-2000", fontsize=7)
axes[2].text(2011.5, axes[2].get_ylim()[1] * 0.93, "test 2011+", fontsize=7)
axes[0].legend(fontsize=6.5, loc="lower right")
fig.tight_layout(); fig.savefig(R / "backtest.png", dpi=150)
