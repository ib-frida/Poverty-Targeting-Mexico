"""Errors of every rule.

2022: out-of-sample scores from 02_train_2022.py, used to choose.
2024: the final test. Models trained on 2022 score households they never saw. Nothing is refitted.
    python code/03_errors.py 2022
    python code/03_errors.py 2024
"""
import hashlib
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from audit import KEY, LONG, OUT, SEED, SHORT, SIZE, Selector, bootstrap_weights, load, measures, prepare, wmean

BOOTSTRAPS = 500
COVERAGE = [0.10, 0.20, 0.30, 0.354, 0.40, 0.435, 0.50, 0.60]
PAIRED = [("OLS, short", "AMAI points"), ("Boosting, short", "OLS, short"), ("OLS, long", "OLS, short"),
          ("OLS, short + size", "OLS, short"), ("OLS, short + size", "AMAI points"), ("OLS, long", "OLS, short + size"),
          ("OLS, long", "AMAI points"), ("Boosting, long", "Boosting, short"), ("Boosting, long", "OLS, long"),
          ("Boosting, long + sex, Indigenous", "Boosting, long")]
# Share of people with a place. Set for 2024 before opening it: the official poverty rate
PLACES = {2022: None, 2024: 0.354}


def test_scores(d):
    """Scores for 2024 from the frozen models."""
    folder = Path("models")
    frozen = json.loads((folder / "settings.json").read_text())["sha256"]
    out = d[KEY].assign(**{"AMAI points": d.amai})
    for rule, name, features in [("OLS, short", "ols_short", SHORT), ("Boosting, short", "boosting_short", SHORT),
                                 ("OLS, short + size", "ols_short_size", SIZE),
                                 ("OLS, long", "ols_long", LONG), ("Boosting, long", "boosting_long", LONG)]:
        f = folder / f"{name}.joblib"
        assert hashlib.sha256(f.read_bytes()).hexdigest() == frozen[f.name], f"{f.name} changed after freezing"
        out[rule] = joblib.load(f).predict(d[features].to_numpy(float))
    out.to_csv(OUT / "scores_2024.csv", index=False)
    return out


year = int(sys.argv[1])
d = load(year)
scores = pd.read_csv(OUT / "scores_2022.csv") if year == 2022 else test_scores(d)
assert (scores[KEY].to_numpy() == d[KEY].to_numpy()).all()
select = {k: Selector(scores[k]) for k in scores.columns.drop(KEY)}
a, masks, band = prepare(d)
size = d.tot_integ.to_numpy(float)
w0 = d.factor.to_numpy(float)

# Two consistent ways to count, and the first draft's mix of both: (places, errors)
COUNTS = {"people": (size, size), "households": (1, 1), "people places, household errors": (size, 1)}


def run(w, places, errors):
    """Places equal the number of poor people, or of poor households when those are counted."""
    cap = w * places
    fixed = PLACES[year] if places is size else None
    share = fixed or wmean(a["poor"], cap)
    return pd.DataFrame({k: measures(a, s(cap, share), w * errors, masks, band) for k, s in select.items()})


rng = np.random.default_rng(SEED)
weights = [w0 * bootstrap_weights(d, rng) for _ in range(BOOTSTRAPS)]
errors, diffs = [], []
for count, units in COUNTS.items():
    point = run(w0, *units)
    boot = np.stack([run(w, *units).to_numpy() for w in weights])
    rules = list(point.columns)
    for j, rule in enumerate(rules):
        lo, hi = np.percentile(boot[:, :, j], [2.5, 97.5], axis=0)
        errors.append(pd.DataFrame({"count": count, "rule": rule, "measure": point.index, "value": point[rule].to_numpy(), "low": lo, "high": hi}))
    for x, y in [p for p in PAIRED if set(p) <= set(rules)]:  # both rules on the same resamples
        gap = boot[:, :, rules.index(x)] - boot[:, :, rules.index(y)]
        lo, hi = np.percentile(gap, [2.5, 97.5], axis=0)
        diffs.append(pd.DataFrame({"count": count, "change": f"{x} minus {y}", "measure": point.index,
                                   "value": (point[x] - point[y]).to_numpy(), "low": lo, "high": hi}))
errors, diffs = pd.concat(errors), pd.concat(diffs)
errors.to_csv(OUT / f"errors_{year}.csv", index=False)
diffs.to_csv(OUT / f"differences_{year}.csv", index=False)

people = w0 * size
curve = pd.DataFrame([{"rule": k, "coverage": c, "exclusion": measures(a, s(people, c), people, masks, band)["exclusion"]}
                      for k, s in select.items() for c in COVERAGE])
curve.to_csv(OUT / f"coverage_{year}.csv", index=False)

pd.set_option("display.width", 250, "display.max_columns", 20, "display.max_rows", 400)
for count in COUNTS:
    print(f"\n== Counting {count}")
    print(errors[errors["count"] == count].pivot(index="measure", columns="rule", values="value")[list(select)].round(1).to_string())
main = errors[(errors["count"] == "people") & errors.measure.str.contains("^(?:exclusion|raw|like)")]
print("\n", main[~main.rule.str.contains("sex")].round(1).to_string(index=False))
print("\n", diffs[diffs.measure.isin(["exclusion", "like|Woman head", "like|Indigenous", "like|Rural", "like|Head 65 or over", "like|5 or more people"])].round(1).to_string(index=False))
print("\n", curve.pivot(index="coverage", columns="rule", values="exclusion").round(1).to_string())
de = (d.amai <= 94).to_numpy(float)  # AMAI's own levels D and E
print(f"\nPoor: {100 * wmean(a['poor'], people):.2f}% of people, {100 * wmean(a['poor'], w0):.2f}% of households")
print(f"Levels D and E: {100 * wmean(de, people):.1f}% of people, {100 * wmean(de, w0):.1f}% of households")
print(pd.Series(measures(a, de, people, masks, band)).round(1).filter(regex="^(excl|incl|missed|raw)").to_string())
