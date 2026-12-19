"""Which added questions cut exclusion? OLS on ENIGH 2022, out of sample.

Exploratory: this was run after seeing the first 2022 results. ENIGH 2024 is not opened.
    python code/04_which_questions_2022.py
"""
import numpy as np
import pandas as pd

from audit import LONG, OUT, SEED, SHORT, Selector, fit, folds, load, measures, ols, prepare, wmean

d = load(2022)
a, masks, band = prepare(d)
w, y = d.factor.to_numpy(float), d.y.to_numpy()
splits = folds(d.upm.to_numpy(), 5, SEED)
SETS = {"Short (AMAI's six)": SHORT,
        "+ household size": SHORT + ["size"],
        "+ size, children, older people": SHORT + ["size", "children", "older"],
        "+ home, appliances, locality": SHORT + ["floor", "water", "fuel", "fridge", "washer", "locality"],
        "Long (all 15)": LONG}
KEEP = ["exclusion", "raw|1 to 2 people", "raw|5 or more people", "raw|Woman head", "raw|Man head", "raw|Head 65 or over"]
rows = []
for name, features in SETS.items():
    x, score = d[features].to_numpy(float), np.zeros(len(d))
    for tr, te in splits:
        score[te] = fit(ols(), x[tr], y[tr], w[tr]).predict(x[te])
    for count, u in (("people", w * d.tot_integ.to_numpy(float)), ("households", w)):
        r = measures(a, Selector(score)(u, wmean(a["poor"], u)), u, masks, band)
        rows.append({"count": count, "questions": name, **{k: r[k] for k in KEEP}})
out = pd.DataFrame(rows).sort_values("count", ascending=False, kind="stable")
out.to_csv(OUT / "questions_2022.csv", index=False)
print(out.round(1).to_string(index=False))
