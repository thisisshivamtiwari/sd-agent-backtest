"""Follow-up (24 Dec 2026): repeated runs per calibrator, scored against the plan in the README.
usage: seeds.py optuna   -> results/v2/optuna_seed<s>.json, s = 0..9 (300 TPE trials; Optuna-45 = best of the first 45)
       seeds.py random   -> results/v2/random_seed<s>.json, s = 0..9 (45 evaluations)
       seeds.py agent N  -> results/v2/agent_run<i>.json, i = 1..N (same loop and prompt as calibrate.py agent)
       seeds.py report   -> results/v2/seeds_summary.json, seeds_table.csv, seeds.png
Every run is resumable: a finished file is skipped."""
import json, sys
import numpy as np, pandas as pd
from w3 import ROOT, PARAMS, observed, score
from calibrate import train_err, do_agent

OUT = ROOT / "results" / "v2"; OUT.mkdir(parents=True, exist_ok=True)
OBS = observed()
SEEDS = range(10)
DEFAULT = {k: v[0] for k, v in PARAMS.items()}


def study(seed, n, sampler):
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    st = optuna.create_study(direction="minimize", sampler=sampler(seed=seed))
    st.enqueue_trial(DEFAULT)
    st.optimize(lambda t: train_err({k: t.suggest_float(k, lo, hi) for k, (_, lo, hi) in PARAMS.items()}), n_trials=n)
    return [dict(params=t.params, train=t.value) for t in st.trials]


def best_of(trials, n):
    b = min(trials[:n], key=lambda t: t["train"])
    s, _ = score(b["params"], OBS)
    return dict(evaluations=n, params=b["params"], scores=s)


def do_search(kind):
    import optuna
    sampler, n, budgets = ((optuna.samplers.TPESampler, 300, (45, 300)) if kind == "optuna"
                           else (optuna.samplers.RandomSampler, 45, (45,)))
    for s in SEEDS:
        f = OUT / f"{kind}_seed{s}.json"
        if f.exists():
            continue
        trials = study(s, n, sampler)
        res = {str(b): best_of(trials, b) for b in budgets}
        json.dump(dict(method=kind, seed=s, best=res, train_by_trial=[round(t["train"], 4) for t in trials]), open(f, "w"), indent=1)
        print(kind, s, {b: round(r["scores"]["test"]["mean"], 2) for b, r in res.items()}, flush=True)


def do_agents(n):
    for i in range(1, n + 1):
        f = OUT / f"agent_run{i}.json"
        if not f.exists():
            do_agent(15, out=f)


def boot_ci(x, b=5000):
    x = np.asarray(x); i = np.random.default_rng(24).integers(0, len(x), (b, len(x)))
    return [round(float(v), 2) for v in np.percentile(x[i].mean(1), [2.5, 97.5])]


def report():
    from scipy.stats import mannwhitneyu, spearmanr
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    runs = []
    for s in SEEDS:
        for kind, budgets in (("optuna", ("45", "300")), ("random", ("45",))):
            f = OUT / f"{kind}_seed{s}.json"
            if f.exists():
                d = json.load(open(f))
                for b in budgets:
                    sc = d["best"][b]["scores"]
                    runs.append(dict(method=f"{kind}-{b}", run=s, train=sc["train"]["mean"], val=sc["val"]["mean"], test=sc["test"]["mean"],
                                     **{f"test_{k}": v for k, v in sc["test"].items() if k != "mean"}))
    for f in sorted(OUT.glob("agent_run*.json")):
        d = json.load(open(f)); sc = d["scores"]
        runs.append(dict(method="agent-45 (new runs)", run=int(f.stem.removeprefix("agent_run")), train=sc["train"]["mean"], val=sc["val"]["mean"],
                         test=sc["test"]["mean"], cost_usd=d["cost_usd"], **{f"test_{k}": v for k, v in sc["test"].items() if k != "mean"}))
    d0 = json.load(open(ROOT / "results" / "agent.json")); sc = d0["scores"]
    runs.append(dict(method="agent-45 (13 Dec run)", run=0, train=sc["train"]["mean"], val=sc["val"]["mean"], test=sc["test"]["mean"],
                     cost_usd=d0["cost_usd"], **{f"test_{k}": v for k, v in sc["test"].items() if k != "mean"}))
    df = pd.DataFrame(runs).round(3)
    df.to_csv(OUT / "seeds_runs.csv", index=False)
    summ = {}
    for m, g in df.groupby("method", sort=False):
        summ[m] = dict(runs=len(g), test_median=round(float(g.test.median()), 2), test_min=round(float(g.test.min()), 2),
                       test_max=round(float(g.test.max()), 2), test_mean=round(float(g.test.mean()), 2),
                       test_mean_ci95=boot_ci(g.test) if len(g) > 1 else None,
                       train_median=round(float(g.train.median()), 2), train_min=round(float(g.train.min()), 2), train_max=round(float(g.train.max()), 2),
                       **{f"test_{k}_median": round(float(g[f"test_{k}"].median()), 2) for k in ("population", "gdp", "co2_excess_ppm")})
    tests = {}
    ag = df[df.method == "agent-45 (new runs)"].test
    for other in ("optuna-45", "optuna-300", "random-45"):
        o = df[df.method == other].test
        if len(ag) and len(o):
            tests[f"agent_new_vs_{other}"] = dict(median_diff=round(float(ag.median() - o.median()), 2),
                                                  mannwhitney_p=round(float(mannwhitneyu(ag, o, alternative="two-sided").pvalue), 4))
    cal = df[df.method != "agent-45 (13 Dec run)"]
    rho, p = spearmanr(cal.train, cal.test)
    seed0 = json.load(open(OUT / "optuna_seed0.json"))["best"] if (OUT / "optuna_seed0.json").exists() else None
    fail = {}
    if len(ag):
        fail["1_agent_result_was_luck"] = bool(ag.median() > df[df.method == "optuna-300"].test.median() + 3)
        fail["2_agent_no_better_than_random"] = bool(ag.median() >= df[df.method == "random-45"].test.median())
    fail["3_fit_doesnt_transfer"] = bool(rho <= 0)
    fail["4_world3_loses_to_trend"] = bool((cal.test > 9.2).all())
    out = dict(summary=summ, comparisons=tests, spearman_train_vs_test=dict(rho=round(float(rho), 3), p=round(float(p), 4), runs=len(cal)),
               seed0_reproduces_13dec=None if seed0 is None else dict(optuna45_test=round(seed0["45"]["scores"]["test"]["mean"], 2),
                                                                       optuna300_test=round(seed0["300"]["scores"]["test"]["mean"], 2)),
               failure_lines=fail)
    json.dump(out, open(OUT / "seeds_summary.json", "w"), indent=1)
    pd.DataFrame([dict(method=m, **v) for m, v in summ.items()]).to_csv(OUT / "seeds_table.csv", index=False)
    print(json.dumps(out, indent=1))

    order = [m for m in ("optuna-45", "optuna-300", "random-45", "agent-45 (new runs)", "agent-45 (13 Dec run)") if m in summ]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))
    for i, m in enumerate(order):
        g = df[df.method == m]
        a1.scatter(np.full(len(g), i) + np.random.default_rng(i).uniform(-0.12, 0.12, len(g)), g.test, s=18, alpha=0.8)
        a1.plot([i - 0.25, i + 0.25], [g.test.median()] * 2, color="k", lw=1.5)
    a1.axhline(9.2, color="#c44e52", ls="--", lw=1, label="log random walk with drift (9.2%)")
    a1.axhline(64.8, color="0.5", ls=":", lw=1, label="World3 standard run (64.8%)")
    a1.set_xticks(range(len(order))); a1.set_xticklabels([m.replace(" (", "\n(") for m in order], fontsize=7)
    a1.set_ylabel("test MAPE 2011-2023, mean of 3 series (%)"); a1.set_title("Each dot is one calibration run; bar = median", fontsize=9)
    a1.legend(fontsize=7); a1.grid(alpha=0.3, axis="y")
    for m in order:
        g = df[df.method == m]; a2.scatter(g.train, g.test, s=18, alpha=0.8, label=m)
    a2.set_xlabel("calibration MAPE 1971-2000 (%)"); a2.set_ylabel("test MAPE 2011-2023 (%)")
    a2.set_title(f"Better fit vs held-out error (Spearman {out['spearman_train_vs_test']['rho']})", fontsize=9)
    a2.legend(fontsize=7); a2.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(OUT / "seeds.png", dpi=150)


if __name__ == "__main__":
    m = sys.argv[1]
    if m in ("optuna", "random"): do_search(m)
    elif m == "agent": do_agents(int(sys.argv[2]))
    elif m == "report": report()
