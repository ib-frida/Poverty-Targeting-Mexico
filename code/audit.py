"""Shared parts of the audit: data, OLS, folds, selection rule and error measures."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

SEED = 20261218
KEY = ["folioviv", "foliohog"]
RAW = "data/raw/{0}/enigh{0}_ns_{1}_csv.zip"
OUT = Path("data/processed")
# August income poverty lines, urban and rural, from each official program
LINES = {2022: {0: 4158.35, 1: 2970.76}, 2024: {0: 4564.97, 1: 3296.92}}
# Questions whose names changed
NAMES = {2022: {}, 2024: {"num_pick": "num_pickup", "combus": "combustible", "agua_ent": "disp_agua"}}

SHORT = ["school", "baths", "cars", "internet", "workers", "bedrooms"]
SIZE = SHORT + ["size"]
LONG = SHORT + ["size", "children", "older", "floor", "water", "fuel", "fridge", "washer", "locality"]
CHECK_ONLY = ["woman_head", "indigenous"]

# Points by AMAI (Asociación Mexicana de Agencias de Inteligencia de Mercado y Opinión), not mine.
# Source: https://www.amai.org/descargas/CUESTIONARIO_AMAI_2022.pdf, kept unchanged for its 2024 rule.
# The MIT licence of this repository does not cover them.
POINTS = {"school": {1: 0, 2: 0, 3: 6, 4: 11, 5: 12, 6: 18, 7: 23, 8: 27, 9: 36, 10: 59, 11: 85},
          "baths": {0: 0, 1: 24, 2: 47}, "cars": {0: 0, 1: 22, 2: 43}, "internet": {0: 0, 1: 32},
          "workers": {0: 0, 1: 15, 2: 31, 3: 46, 4: 61}, "bedrooms": {0: 0, 1: 8, 2: 16, 3: 24, 4: 32}}
FLOOR = 100  # pesos a month: stops a few near-zero incomes from driving the log


def number(x):
    return pd.to_numeric(x, errors="coerce")


def load(year):
    """One row per household: answers, groups for the audit, income and survey design."""
    table = lambda t: pd.read_csv(RAW.format(year, t), low_memory=False).rename(columns=NAMES[year])
    d = pd.read_csv(OUT / f"households_{year}.csv").reindex(
        columns=KEY + ["factor", "tot_integ", "rururb", "ictpc", "plp", "plp_e", "est_dis", "upm", "nse_points"])
    n = len(d)
    c = table("concentradohogar")[
        KEY + ["sexo_jefe", "edad_jefe", "educa_jefe", "ocupados", "tam_loc"]]
    h = table("hogares")[
        KEY + ["conex_inte", "num_auto", "num_van", "num_pickup", "num_refri", "num_lavad"]]
    v = table("viviendas")[
        ["folioviv", "excusado", "bano_comp", "cuart_dorm", "mat_pisos", "disp_agua", "combustible"]]
    p = table("poblacion")[KEY + ["parentesco", "edad", "hablaind", "etnia"]]

    # Guests and live-in domestic workers are not household members
    members = p[~(p.parentesco.between(400, 499) | p.parentesco.between(700, 799))]
    ages = members.assign(children=members.edad <= 12, older=members.edad >= 65).groupby(KEY)[["children", "older"]].sum()
    # Head (101) or partner (201 to 299)
    couple = members[(members.parentesco == 101) | members.parentesco.between(201, 299)]
    ind = couple.assign(indigenous=number(couple.hablaind) == 1, indigenous_self=number(couple.etnia) == 1
                        ).groupby(KEY)[["indigenous", "indigenous_self"]].max().astype(int)

    d = (d.merge(c, on=KEY, validate="1:1").merge(h, on=KEY, validate="1:1")
         .merge(v, on="folioviv", validate="m:1")
         .merge(ages.reset_index(), on=KEY, validate="1:1").merge(ind.reset_index(), on=KEY, validate="1:1"))
    assert len(d) == n

    d["school"] = number(d.educa_jefe)
    baths = number(d.bano_comp)
    # No toilet: the survey skips the bathroom question, so the answer is zero
    # (one 2024 home has a toilet and a shower in separate rooms, and a blank: also zero)
    assert (d.loc[baths.isna(), "excusado"] == 1).sum() <= 1
    d["baths"] = baths.fillna(0).clip(upper=2)
    d["cars"] = d[["num_auto", "num_van", "num_pickup"]].apply(number).clip(lower=0).sum(axis=1).clip(upper=2)  # -1 is "not stated"
    d["internet"] = (number(d.conex_inte) == 1).astype(int)
    d["workers"] = d.ocupados.clip(upper=4)
    d["bedrooms"] = d.cuart_dorm.clip(upper=4)
    d["size"] = d.tot_integ.clip(upper=8)
    d["children"] = d.children.clip(upper=4)
    d["older"] = d.older.clip(upper=2)
    d["floor"] = number(d.mat_pisos).fillna(2)  # one blank: the most common answer
    d["water"] = number(d.disp_agua).fillna(3).clip(upper=3)  # piped inside, piped on the plot, none
    d["fuel"] = number(d.combustible).map({1: 1, 2: 1, 3: 2, 4: 2, 5: 2}).fillna(3)  # wood or charcoal, gas or electric, other or does not cook
    d["fridge"] = (number(d.num_refri) > 0).astype(int)
    d["washer"] = (number(d.num_lavad) > 0).astype(int)
    d["locality"] = d.tam_loc
    d["woman_head"] = (d.sexo_jefe == 2).astype(int)
    d["older_head"] = (d.edad_jefe >= 65).astype(int)
    assert d[LONG + CHECK_ONLY].notna().all().all()

    d["amai"] = sum(d[q].map(t) for q, t in POINTS.items())
    scored = d.nse_points.notna()
    assert (d.amai[scored] == d.nse_points[scored]).all()
    d["y"] = np.log(d.ictpc.clip(lower=FLOOR))
    d["ratio"] = d.ictpc / d.rururb.map(LINES[year])
    assert ((d.ratio < 1) == (d.plp == 1)).all()
    return d


def ols():
    return make_pipeline(OneHotEncoder(handle_unknown="ignore", drop="first"), LinearRegression())


def fit(model, x, y, w):
    step = {"linearregression__sample_weight": w} if hasattr(model, "steps") else {"sample_weight": w}
    return model.fit(x, y, **step)


def folds(groups, k, seed):
    """Random folds that keep each sampling area whole."""
    ids = np.unique(groups)
    fold = dict(zip(ids, np.random.default_rng(seed).permutation(len(ids)) % k))
    f = np.array([fold[g] for g in groups])
    return [(np.flatnonzero(f != i), np.flatnonzero(f == i)) for i in range(k)]


class Selector:
    """Enrol the lowest scores until they hold a share of people (or households, if w counts households).

    Households tied at the cut-off get the same chance of selection. This equals the average
    over every random way of breaking the tie.
    """
    def __init__(self, score):
        _, self.level = np.unique(np.round(np.asarray(score, float), 10), return_inverse=True)

    def __call__(self, w, share):
        mass = np.bincount(self.level, weights=w)
        before = np.cumsum(mass) - mass
        chance = np.clip((share * w.sum() - before) / np.where(mass > 0, mass, 1), 0, 1)
        return chance[self.level]


def bootstrap_weights(d, rng):
    """Resample sampling areas within strata (Rao-Wu: n-1 areas drawn from n)."""
    areas = d[["est_dis", "upm"]].drop_duplicates()
    code = pd.factorize(pd.MultiIndex.from_frame(d[["est_dis", "upm"]]))[0]
    mult = np.ones(len(areas))
    for pos in areas.reset_index(drop=True).groupby("est_dis").indices.values():
        n = len(pos)
        if n > 1:
            mult[pos] = np.bincount(rng.integers(0, n, n - 1), minlength=n) * n / (n - 1)
    return mult[code]


def wmean(x, w):
    return float(np.sum(x * w) / np.sum(w))


GROUPS = {"Woman head": ("woman_head", 1), "Man head": ("woman_head", 0),
          "Indigenous": ("indigenous", 1), "Not Indigenous": ("indigenous", 0),
          "Indigenous, self-identified": ("indigenous_self", 1), "Not, self-identified": ("indigenous_self", 0),
          "Rural": ("rururb", 1), "Urban": ("rururb", 0),
          "Head 65 or over": ("older_head", 1), "Head under 65": ("older_head", 0),
          "1 to 2 people": ("size_band", 0), "3 to 4 people": ("size_band", 1), "5 or more people": ("size_band", 2)}
PAIRS = [("Woman head", "Man head"), ("Indigenous", "Not Indigenous"),
         ("Indigenous, self-identified", "Not, self-identified"), ("Rural", "Urban"),
         ("Head 65 or over", "Head under 65"), ("5 or more people", "1 to 2 people")]


def measures(d, sel, w, masks, band):
    """All measures for one rule. The weights w decide whether people or households are counted. In percent."""
    poor = d["poor"]
    miss = 100 * (1 - sel)
    r = {"exclusion": wmean(miss[poor], w[poor]),
         "inclusion": 100 * wmean(sel * ~poor, w) / wmean(sel, w),
         "missed_extreme": wmean(miss[d["extreme"]], w[d["extreme"]]),
         "gap_of_missed": 100 * wmean((1 - d["ratio"])[poor], (w * (1 - sel))[poor])}
    target = np.bincount(band[poor], weights=w[poor], minlength=10)
    adjusted = {}
    for name, m in masks.items():
        g = m & poor
        r["raw|" + name] = wmean(miss[g], w[g])
        den = np.bincount(band[g], weights=w[g], minlength=10)
        num = np.bincount(band[g], weights=(w * miss)[g], minlength=10)
        ok = den > 0
        adjusted[name] = np.sum(target[ok] * num[ok] / den[ok]) / target[ok].sum()
    for a, b in PAIRS:
        r[f"gap|{a}"] = r["raw|" + a] - r["raw|" + b]
        r[f"like|{a}"] = adjusted[a] - adjusted[b]
    return r


def prepare(d):
    """Arrays the measures need: who is poor, group masks, and ten income bands among the poor."""
    d["size_band"] = pd.cut(d.tot_integ, [0, 2, 4, 99], labels=False)
    a = {"poor": (d.plp == 1).to_numpy(), "extreme": (d.plp_e == 1).to_numpy(), "ratio": d.ratio.to_numpy()}
    masks = {k: (d[c] == val).to_numpy() for k, (c, val) in GROUPS.items()}
    edges = np.quantile(a["ratio"][a["poor"]], np.linspace(0, 1, 11)[1:-1])
    return a, masks, np.digitize(a["ratio"], edges)
