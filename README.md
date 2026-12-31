# sd-agent-backtest

Can an LLM act as the calibrator of a system-dynamics model? And if it can, does that make the
model better at predicting what actually happened next? This is a one-day pilot of that question
on World3, the model behind *The Limits to Growth*. I calibrated it on 1971–2000 and scored it
on 2001–2023, which it never saw.

I built it before applying to Prof Gavin Conibeer's UNSW Taste of Research project *"An AI systems
dynamics approach to modelling complex systems related to sustainability"*. The project proposes
to validate an AI-assisted system-dynamics model by checking whether it predicts past outcomes,
and that is the test I run here, at a very small scale.

> **Follow-up at a glance (24 Dec), and a correction.** With 10 seeds per optimiser and 5 new agent runs, the agent's 25.5% below was a lucky run: new runs reached 27.7% (median), and plain random search with the same 45 evaluations did as well or better (24.6%). Calibration fit barely predicted test error, and the trend line still wins at 9.2%. The 13 Dec numbers below are kept. See [Follow-up](#follow-up-24-december-2026).

> **Follow-up 2 (31 Dec): timing check.** World3 was read at 1 January, while the observed series are mid-year or annual averages. Re-scoring every saved run at mid-year changes the calibrated test errors by 0.3 points or less, and none of the 24 Dec conclusions change. The uncalibrated standard run's GDP error moves by 1.7 points (29.1% to 30.8%), crossing one of my pre-set lines. See [Follow-up 2](#follow-up-2-31-december-2026-does-the-reading-date-matter).

## Setup

- **Model.** pyworld3 (a Python implementation of World3), dt = 0.5 years, run from 1900 (`scripts/w3.py`).
- **Observed series**, each indexed to 1970 = 1, compared with a World3 variable that is also
  indexed to 1970:
  - world population (OWID) vs World3 `pop`;
  - world GDP in constant 2015 US$ (World Bank NY.GDP.MKTP.KD) vs `io` (industrial output),
    as a proxy;
  - excess atmospheric CO2 (NOAA Mauna Loa annual mean minus 280 ppm) vs `ppol` (persistent
    pollution), as a proxy.
- **Windows.** Calibration 1971–2000, validation 2001–2010, test 2011–2023. No calibrator ever
  sees the validation or test error.
- **Error.** Mean absolute percentage error (MAPE) per series, averaged over the three series.
- **Nine tunable constants** with ranges (life expectancy, family size, fertility, capital-output
  ratio, capital lifetime, consumption share, pollution generation, pollution delay, resource
  usage). The "1" and "2" policy variants are tied, so one value covers the whole run.
- **Calibrators** (`scripts/calibrate.py`):
  - **(a) standard run**: default World3 constants;
  - **(b) Optuna**: TPE sampler, seed 0, 45 and 300 evaluations, starting from the defaults;
  - **(c) LLM agent**: Claude Haiku sees the parameter meanings, ranges and the best 12 sets so
    far with their calibration error. Each round it names the feedback loops it wants to change
    and proposes 3 new sets. 15 rounds = 45 evaluations, about USD 0.12 in total;
  - **(d) no World3**: a random walk with drift on log values, fitted 1960–2000.

## Results

Test-window MAPE, 2011–2023 (`results/mape_table.csv`):

| method | evaluations | population | GDP | excess CO2 | mean |
|---|---|---|---|---|---|
| World3 standard run | 0 | 9.6% | 29.1% | 155.7% | **64.8%** |
| World3 + Optuna | 45 | 6.8% | 14.1% | 63.2% | **28.0%** |
| World3 + Optuna | 300 | 9.8% | 13.6% | 53.8% | **25.8%** |
| World3 + LLM-agent calibrator | 45 | 10.3% | 23.6% | 42.7% | **25.5%** |
| Log random walk with drift (no World3) | – | 9.8% | 14.2% | 3.7% | **9.2%** |

Calibration-window (1971–2000) mean MAPE: standard 13.5%, Optuna-45 6.7%, Optuna-300 6.2%,
agent 7.6%.

![backtest curves](results/backtest.png)

What I take from this:

1. **Calibration fixed most of the standard run's error.** World3's default run overshoots the
   pollution proxy badly and has industrial output turning down after about 2015. Any calibration
   cut the test error by more than half.
2. **The LLM agent matched Optuna-300 on held-out error with 45 evaluations.** It did not get
   there by fitting the calibration window better (its calibration error was the worst of the
   three). It took a different route: it fitted the CO2 proxy much better and population and GDP
   worse. Its reasoning log (`results/agent.json`) shows it mostly adjusted the pollution loop
   (generation factor 0.76, transmission delay 19.5 years) and the capital loop, and left the
   resource loop near default. One run with no repeats, so this may be luck as much as skill.
   *Follow-up, 24 December 2026: with repeats, it was on the lucky side; see below.*
3. **A trend line beat every World3 variant**, mainly because none of them tracks the CO2 proxy:
   9.2% test MAPE against about 25%. For "predict past outcomes" validation this is the baseline
   any model needs to beat, and in this setup World3 does not.
4. **Proxies are the weakest link.** World3's persistent-pollution stock is not atmospheric CO2,
   and industrial output is not GDP. Some of what looks like calibration failure is the mapping.

## Limitations

- **Correction, 17 December 2026.** The Claude calls on this page went through a Claude Code account that adds its own
  standing instructions to every request, on top of the prompt shown here. They ask for caution and for checking
  things. This page did not say so before. It affects only the LLM-agent arm, which may have proposed more careful
  parameter changes than the model would by default. The default and Optuna arms are not affected.
- One run per calibrator, one seed, 3 indexed series. No uncertainty intervals.
- Proxy series, as above. A serious version would compare against variables World3 actually
  models, as in the published World3 data comparisons.
- Nine constants out of many. The agent and Optuna could only move what I exposed.
- The agent's cost is the API-equivalent cost reported by the Claude Code CLI.

## Follow-up, 24 December 2026

The results above are unchanged. This section closes the gap named in Limitations: one run per
calibrator, one seed, no uncertainty.

### Plan (written 24 Dec, before running)

**Question.** Does the 13 Dec reading hold once each calibrator is run several times: did the LLM
agent really match Optuna-300 with 45 evaluations, or was that one lucky run? And is the agent any
better than plain random search with the same budget?

**Runs** (`scripts/seeds.py`, same model, data, windows, nine constants and error as above):
- **Optuna (TPE)**, seeds 0 to 9, 300 evaluations each, default constants as the first trial. The
  Optuna-45 result for a seed is the best of that study's first 45 trials (TPE with a fixed seed
  makes the same first 45 trials either way). Seed 0 must reproduce the 13 Dec numbers.
- **Random search**, seeds 0 to 9, 45 evaluations each (defaults first, then uniform within the
  ranges). New arm: the fair "no intelligence" baseline at the agent's budget.
- **LLM agent**, 5 new runs of the same 15-round, 45-evaluation loop with the same prompt. Claude
  calls can't be seeded, so these are plain repeats. About 75 Haiku calls, roughly USD 0.60. The
  13 Dec run is kept as run 0 and reported separately from the 5 new ones.
- The trend baseline has no randomness, so it stays at one number (9.2%).

**Measures.** For each method: test-window (2011–2023) mean MAPE across runs as median, min–max and
a bootstrap 95% interval for the mean over runs; the same for the calibration window. Agent vs
Optuna-45, Optuna-300 and random-45 on test MAPE: difference in medians and a Mann–Whitney test.
And across every calibrated run, the Spearman correlation between calibration and test MAPE (does
a better fit predict better held-out error?).

**What counts as a failure**, fixed now:
1. The 13 Dec agent result was luck: the median test MAPE of the 5 new agent runs is more than 3
   points worse than the median of the 10 Optuna-300 runs.
2. The agent adds nothing over random search: the median test MAPE of the 5 new agent runs is not
   lower than the median of the 10 random-45 runs.
3. Fitting doesn't transfer: across all calibrated runs, Spearman between calibration and test MAPE
   is 0 or below.
4. World3 still loses to the trend line: every calibrated run has test MAPE above 9.2%.

Any of these will be reported as it is. With 5 agent runs, only large differences can show up as
significant; I'll say so rather than read much into p-values.

### Results (24 December 2026)

Numbers from `results/v2/seeds_summary.json` and `seeds_runs.csv` (one row per run). Optuna seed 0
reproduces the 13 Dec numbers (28.0% at 45 evaluations, 25.8% at 300). The 5 new agent runs cost
USD 0.37 in total, all 15 rounds completed in each.

**First, this changes one reading from 13 December.** I wrote that the agent matched Optuna-300 with
45 evaluations. Across repeats it doesn't quite: none of the 5 new agent runs got below the 13 Dec run's
25.5%, their median is 2.1 points worse than Optuna-300's, and plain random search with the same 45
evaluations did at least as well as the agent. The 13 Dec run was on the lucky side.

Test-window (2011–2023) mean MAPE across runs:

| method | runs | median | min–max | mean (95% interval) | calibration MAPE, median | population | GDP | excess CO2 |
|---|---|---|---|---|---|---|---|---|
| Optuna, 45 evaluations | 10 | 25.8% | 21.0–35.8 | 26.3 (23.5–29.3) | 7.7% | 6.1% | 20.9% | 52.0% |
| Optuna, 300 evaluations | 10 | 25.6% | 20.7–30.2 | 25.3 (23.6–27.0) | 6.7% | 7.0% | 20.7% | 47.4% |
| Random search, 45 evaluations | 10 | 24.6% | 17.8–37.0 | 25.1 (21.8–28.8) | 7.4% | 8.4% | 24.7% | 34.8% |
| LLM agent, 45 evaluations (new runs) | 5 | 27.7% | 27.3–30.8 | 28.3 (27.4–29.7) | 8.3% | 16.7% | 31.7% | 31.8% |
| LLM agent, 13 Dec run | 1 | 25.5% | – | – | 7.6% | 10.3% | 23.6% | 42.7% |
| Log random walk with drift (no World3) | – | 9.2% | – | – | – | 9.8% | 14.2% | 3.7% |

(The last three columns are medians of each series' test MAPE.)

![repeated runs](results/v2/seeds.png)

Agent (new runs) against the others, test MAPE: +1.9 points vs Optuna-45 (Mann–Whitney p = 0.59),
+2.1 vs Optuna-300 (p = 0.03), +3.1 vs random-45 (p = 0.13).

Against the failure lines fixed before running:

1. **The 13 Dec agent result was luck: not failed on the line I set, but close.** The new runs' median is
   2.1 points worse than Optuna-300, inside the 3-point line. But all 5 are worse than the 13 Dec run,
   and the gap to Optuna-300 is consistent (p = 0.03).
2. **The agent adds nothing over random search: failed.** Random search with the same budget has a lower
   median test error (24.6% vs 27.7%) and also a better calibration fit (7.4% vs 8.3%). The agent is the
   worst of the four at the task it was given, fitting 1971–2000.
3. **Fitting doesn't transfer: not failed, but only just.** Across the 35 calibrated runs, Spearman between
   calibration and test error is 0.25 (p = 0.14): a better fit barely predicts a better held-out score.
   Optuna-300 fits better than Optuna-45 (6.7% vs 7.7%) and tests the same (25.6% vs 25.8%).
4. **World3 still loses to the trend line: failed.** The best of all 35 runs scores 17.8%, against 9.2%.

What I take from it:

- **The agent is consistent, not better.** Its 5 runs sit in a narrow band (27.3–30.8%), where Optuna and
  random search spread from about 18% to 37%. It makes the same trade each time as on 13 Dec: it fits
  the CO2 proxy better than Optuna does and population and GDP much worse. Consistency could be worth
  something for a modeller, but on this test it doesn't buy accuracy.
- **With nine constants and 45 evaluations, search strategy matters less than luck.** Seed-to-seed spread
  (up to 19 points) is larger than any difference between methods.
- **The real limit is the model and the proxies, not the calibrator.** No calibration of these nine
  constants gets World3 near a trend line on these series, and a better fit doesn't reliably help.
  For "predict past outcomes" validation, the comparison with a trend baseline is the one that matters.

Limits of this follow-up: the same three proxy series and nine constants; 5 agent runs is few; the
Claude calls went through the same account with its own standing instructions (correction note in
Limitations), so the agent arm may differ from Haiku's default behaviour; the trend baseline is a single
deterministic fit.

## Follow-up 2, 31 December 2026: does the reading date matter?

Nothing above is changed by this section.

### Plan (written 31 Dec, before running)

**Why.** In another pilot I found a timing bug in my own code: the clock was read wrongly, and
it changed a headline number. So I checked this one for the same kind of problem. There is one
timing choice here that I never tested. World3 gives a value every half year, and `w3.py`
takes the value at the start of each year (1 January). The observed series are not
start-of-year values. OWID population is a mid-year estimate, World Bank GDP is a whole-year
total, and NOAA CO2 is an annual mean. So the closer match is World3 at mid-year (t + 0.5),
indexed to mid-1970.

**What I run** (`scripts/timing.py`). I re-score every parameter set already saved, with no
new calibration: the standard run, the 13 Dec Optuna-45, Optuna-300 and agent runs, the 10
Optuna seeds at 45 and 300 evaluations, the 10 random-search seeds and the 5 new agent runs.
Each one gets calibration and test MAPE under both readings, start-of-year (as before) and
mid-year. The trend baseline uses only observed data, so it doesn't change. No model calls
are made.

**What counts as a failure**, fixed now:
1. The median test MAPE of any method moves by more than 1.0 point.
2. Any of the four 24 Dec verdicts (agent luck, agent vs random, fit transfer, World3 vs
   trend) flips.
3. Any number in the 13 Dec table moves by more than 1.0 point.

If any of these happens, the earlier numbers depend on the reading date, and I'll add a
correction note at the top. One limit is already known: the parameters were picked under the
old reading. This run shows whether the scores are sensitive to the date. It doesn't show
what a calibrator would pick under the new reading.

### Results (31 December 2026)

Re-scoring all 39 saved parameter sets took 17 seconds (`results/v3/timing_runs.csv`,
`timing_summary.json`). First, a check: the 1 January reading reproduces the saved
24 Dec numbers exactly (largest difference 0.000). The model's time grid is also the one
`w3.py` assumes.

**Failure line 3 was crossed, in one place.** For the uncalibrated *standard run*, GDP test
MAPE goes from 29.1% to 30.8% (+1.7 points), and its mean test MAPE from 64.8% to 65.6%. The
standard run grows faster than the data, so reading it half a year later makes the gap a bit
bigger. In the 13 Dec table, no calibrated number moves by more than 0.32 points.

Median test MAPE, start-of-year vs mid-year reading:

| method | 1 January (as reported) | mid-year | change |
|---|---|---|---|
| World3 standard run | 64.82 | 65.60 | +0.78 |
| 13 Dec Optuna-45 | 28.02 | 28.16 | +0.14 |
| 13 Dec Optuna-300 | 25.75 | 25.82 | +0.07 |
| 13 Dec agent | 25.51 | 25.72 | +0.21 |
| Optuna-45, 10 seeds | 25.80 | 25.93 | +0.13 |
| Optuna-300, 10 seeds | 25.64 | 25.73 | +0.09 |
| random-45, 10 seeds | 24.61 | 24.77 | +0.16 |
| agent-45, 5 new runs | 27.73 | 27.94 | +0.21 |

- Failure line 1 (median moves by more than 1 point): not crossed. The largest change among
  the calibrators is +0.21.
- Failure line 2 (a 24 Dec verdict flips): not crossed. All four verdicts are the same under
  both readings. Spearman between calibration and test MAPE goes from 0.25 to 0.26.
- Failure line 3 (a 13 Dec number moves by more than 1 point): crossed, but only for the
  standard run's GDP column, as described above.

**What this means.** The reading date doesn't explain any result in this repo. Every change
makes the errors slightly larger, because World3 runs ahead of the data. Mid-year is the more
correct reading, but the earlier conclusions stand, and I've left the earlier numbers as they
were. If I recalibrated under the mid-year reading, the calibrators might pick slightly
different values. I didn't do that here.

## Reproduce

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python pyworld3 optuna statsmodels pandas matplotlib
cd scripts
../.venv/bin/python calibrate.py arima
../.venv/bin/python calibrate.py optuna 45 && ../.venv/bin/python calibrate.py optuna 300
../.venv/bin/python calibrate.py agent 15     # needs the Claude Code CLI
../.venv/bin/python report.py
```

Follow-up (24 Dec), from `scripts/` (about 40 minutes for the searches; the agent runs need the Claude Code CLI):

```bash
../.venv/bin/python seeds.py optuna && ../.venv/bin/python seeds.py random
../.venv/bin/python seeds.py agent 5
../.venv/bin/python seeds.py report   # results/v2/seeds_summary.json, seeds_table.csv, seeds_runs.csv, seeds.png
```

`data/owid_world.csv` holds the observed series used here (OWID population, World Bank GDP,
NOAA Mauna Loa CO2).

Follow-up 2 (31 Dec), from `scripts/` (under a minute, no model calls; also needs `scipy`):

```bash
../.venv/bin/python timing.py   # results/v3/timing_runs.csv, timing_summary.json
```

## Licence

MIT for the code. pyworld3, OWID, World Bank and NOAA data are under their own licences.
