"""Poor people missed at each income level, ENIGH 2024. Uses the saved scores: nothing is refitted.

    python code/05_income_steps_2024.py
"""
import numpy as np
import pandas as pd

from audit import KEY, OUT, SEED, Selector, bootstrap_weights, load, wmean

PLACES, BOOTSTRAPS = 0.354, 500
STEPS = ["Under 25%", "25 to 50%", "50 to 75%", "75 to 100%"]  # income as a share of the poverty line

d = load(2024)
scores = pd.read_csv(OUT / "scores_2024.csv")
assert (scores[KEY].to_numpy() == d[KEY].to_numpy()).all()
people = (d.factor * d.tot_integ).to_numpy(float)
poor = (d.plp == 1).to_numpy()
step = np.clip((d.ratio.to_numpy() * 4).astype(int), 0, 3)
select = {k: Selector(scores[k]) for k in scores.columns.drop(KEY)}


def missed(w):
    return np.array([[100 * (1 - wmean(sel[m], w[m])) for m in (poor & (step == i) for i in range(4))]
                     for sel in (s(w, PLACES) for s in select.values())])


rng = np.random.default_rng(SEED)
point = missed(people)
low, high = np.percentile([missed(people * bootstrap_weights(d, rng)) for _ in range(BOOTSTRAPS)], [2.5, 97.5], axis=0)
out = pd.DataFrame([{"rule": rule, "income": name, "value": point[r, i], "low": low[r, i], "high": high[r, i],
                     "share_of_poor": 100 * people[poor & (step == i)].sum() / people[poor].sum(),
                     "households": int((poor & (step == i)).sum())}
                    for r, rule in enumerate(select) for i, name in enumerate(STEPS)])
out.to_csv(OUT / "income_steps_2024.csv", index=False)
print(out.round(1).to_string())
