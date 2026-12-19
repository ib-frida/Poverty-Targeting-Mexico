"""Train the models on ENIGH 2022 only, score every household, and save the chosen models.

Scores are out of sample: each household is scored by models that never saw its sampling
area (UPM). ENIGH 2024 is not opened. Needs the output of 01_reproduce.py.
    python code/02_train_2022.py
"""
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "6")  # more threads made boosting slower here
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "6")

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from audit import CHECK_ONLY, FLOOR, KEY, LONG, OUT, SEED, SHORT, SIZE, fit, folds, load, ols, wmean

MODELS = Path("models")
GRID = [dict(learning_rate=0.05, max_iter=n, max_leaf_nodes=l, min_samples_leaf=m)
        for n in (150, 400) for l in (8, 20) for m in (50, 200)]


def boosting(params):
    return HistGradientBoostingRegressor(random_state=SEED, early_stopping=False, **params)


def tune(x, y, w, groups):
    """Choose boosting settings by prediction error only, never by errors between groups."""
    loss = np.zeros(len(GRID))
    for tr, te in folds(groups, 3, SEED + 1):
        for i, params in enumerate(GRID):
            m = fit(boosting(params), x[tr], y[tr], w[tr])
            loss[i] += np.sum(w[te] * (y[te] - m.predict(x[te])) ** 2)
    return GRID[int(loss.argmin())]


def out_of_sample(d, features, with_boosting):
    x, y, w, g = d[features].to_numpy(float), d.y.to_numpy(), d.factor.to_numpy(float), d.upm.to_numpy()
    lin, gb, chosen = np.zeros(len(d)), np.zeros(len(d)), []
    for tr, te in folds(g, 5, SEED):
        lin[te] = fit(ols(), x[tr], y[tr], w[tr]).predict(x[te])
        if not with_boosting:
            continue
        params = tune(x[tr], y[tr], w[tr], g[tr])
        chosen.append(params)
        gb[te] = fit(boosting(params), x[tr], y[tr], w[tr]).predict(x[te])
    return lin, gb, chosen


if __name__ == "__main__":
    d = load(2022)
    w = d.factor.to_numpy(float)
    scores, settings = {"AMAI points": d.amai.to_numpy()}, {}
    for label, features, both in [("short", SHORT, True), ("short + size", SIZE, False), ("long", LONG, True),
                                  ("long + sex, Indigenous", LONG + CHECK_ONLY, True)]:
        lin, gb, settings[label] = out_of_sample(d, features, both)
        for m, s in (("OLS", lin), ("Boosting", gb)) if both else (("OLS", lin),):
            scores[f"{m}, {label}"] = s
            r2 = 1 - wmean((d.y - s) ** 2, d.factor) / wmean((d.y - wmean(d.y, d.factor)) ** 2, d.factor)
            print(f"{m}, {label}: out-of-sample R2 {r2:.3f}")
    pd.DataFrame({**{k: d[k] for k in KEY}, **scores}).to_csv(OUT / "scores_2022.csv", index=False)

    # Models for the 2024 test: same steps, all of 2022
    MODELS.mkdir(exist_ok=True)
    final = {}
    x, y, g = d[SIZE].to_numpy(float), d.y.to_numpy(), d.upm.to_numpy()
    joblib.dump(fit(ols(), x, y, w), MODELS / "ols_short_size.joblib")
    final["short + size"] = {"features": SIZE}
    for label, features in [("short", SHORT), ("long", LONG)]:
        x = d[features].to_numpy(float)
        params = tune(x, y, w, g)
        final[label] = {"features": features, "boosting": params, "chosen_in_folds": settings[label]}
        joblib.dump(fit(ols(), x, y, w), MODELS / f"ols_{label}.joblib")
        joblib.dump(fit(boosting(params), x, y, w), MODELS / f"boosting_{label}.joblib")
    final["sha256"] = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(MODELS.glob("*.joblib"))}
    (MODELS / "settings.json").write_text(json.dumps({"seed": SEED, "income_floor": FLOOR, **final}, indent=2))
