"""Reproduce published results and save one row per household.

1. Official income poverty: the income section of the official program is run, unchanged, on
   INEGI's files. The code is read from the official zip, so none of it is copied here.
2. For 2022 only, AMAI's socioeconomic levels (NSE), 2024 rule. AMAI's shares for ENIGH 2024
   use its newer 2026 rule, so there is nothing to match that year.

Run from the project folder:
    python code/01_reproduce.py 2022 [work_folder]
    python code/01_reproduce.py 2024 [work_folder]
Unzipped files (about 1 GB) go to the work folder, or to a temporary one that is deleted at the end.
"""
import os
import shutil
import sys
import tempfile
import warnings
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("data/processed").resolve()
KEY = ["folioviv", "foliohog"]
YEARS = {
    2022: {"program": "Python_MMP_2022.zip", "results": "pobreza22.csv", "start": "# Parte VII\n",
           "end": "del aguinaldo22, concen", "published": (43.5, 41.2, 50.6)},  # CONEVAL
    2024: {"program": "pm_algoritmo_python.zip", "results": "pobreza_24.csv", "start": "# Parte VII ----",
           "end": "del aguinaldo, concen", "published": (35.4, 32.0, 47.4)},  # INEGI
}
TABLES = ["viviendas", "hogares", "poblacion", "concentradohogar", "trabajos",
          "ingresos", "gastoshogar", "gastospersona"]


def raw(year):
    return Path("data/raw").resolve() / str(year)


def read_from_program(year, suffix):
    with zipfile.ZipFile(raw(year) / YEARS[year]["program"]) as z:
        name = next(n for n in z.namelist() if n.endswith(suffix))
        return z.read(name)


def official_income(year, work):
    """Run the program's Part VII (income) and return one row per household."""
    data = work / "Bases de datos"
    data.mkdir(parents=True, exist_ok=True)
    (work / "Bases").mkdir(exist_ok=True)
    (work / "bases").mkdir(exist_ok=True)  # the program uses both spellings
    for t in TABLES:
        with zipfile.ZipFile(raw(year) / f"enigh{year}_ns_{t}_csv.zip") as z:
            if t not in ("gastoshogar", "gastospersona"):
                z.extract(f"{t}.csv", data)
                continue
            # Spending is too large for most laptops. Keep only what the program uses:
            # payments in kind (G4) and gifts in kind (G5, G6).
            cols = KEY + ["clave", "tipo_gasto", "gasto_nm", "gas_nm_tri",
                          "frecuencia" if t == "gastoshogar" else "frec_rem"]
            with z.open(f"{t}.csv") as f:
                parts = [d[d["tipo_gasto"].isin(["G4", "G5", "G6"])]
                         for d in pd.read_csv(f, usecols=cols, dtype=str, keep_default_na=False, chunksize=500_000)]
            pd.concat(parts).to_csv(data / f"{t}.csv", index=False)

    code = read_from_program(year, ".py").decode("utf-8")
    code = code.replace("\r\n", "\n")
    start, end = code.index(YEARS[year]["start"]), code.index(YEARS[year]["end"])
    home = os.getcwd()
    os.chdir(work)
    try:
        # Loaded in earlier parts of the program
        env = {"pd": pd, "np": np,
               "pobla": pd.read_csv("Bases de datos/poblacion.csv", low_memory=False),
               "concen": pd.read_csv("Bases de datos/concentradohogar.csv", low_memory=False)}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            exec(compile(code[start:end], "official Part VII", "exec"), env)
    finally:
        os.chdir(home)
    return env["p_ing"]


def check_income(year, p):
    with zipfile.ZipFile(raw(year) / YEARS[year]["program"]) as z:
        name = next(n for n in z.namelist() if n.endswith(YEARS[year]["results"]))
        with z.open(name) as f:
            official = pd.read_csv(f, usecols=KEY + ["factor", "rururb", "ictpc", "plp"])
    print(f"\n== Income poverty {year}, share of people ==")
    people = official[KEY].merge(p, on=KEY, how="left", validate="m:1")
    assert people["plp"].notna().all()
    national, urban, rural = YEARS[year]["published"]
    share = lambda d: 100 * np.average(d["plp"], weights=d["factor"])
    for label, d, pub in [("National", people, national), ("Urban", people[people.rururb == 0], urban),
                          ("Rural", people[people.rururb == 1], rural)]:
        print(f"{label:9s} ours {share(d):.2f}%   published {pub}%")

    print("\n== Against the official household results ==")
    hh = official.drop_duplicates(KEY).merge(p, on=KEY, how="outer", suffixes=("_off", ""), indicator=True)
    both = hh[hh["_merge"] == "both"]
    gap = (both["ictpc"] - both["ictpc_off"]).abs()
    print("households:", hh["_merge"].value_counts().to_dict())
    print(f"largest income gap: {gap.max():.6f} pesos; households over 1 peso: {(gap > 1).sum()}")
    print("households classified differently:", int((both["plp"] != both["plp_off"]).sum()))


# Points of AMAI's 2022 rule, kept unchanged for 2024
SCHOOL = {1: 0, 2: 0, 3: 6, 4: 11, 5: 12, 6: 18, 7: 23, 8: 27, 9: 36, 10: 59, 11: 85}
BATH, CARS, WORK, BEDS, INTERNET = [0, 24, 47], [0, 22, 43], [0, 15, 31, 46, 61], [0, 8, 16, 24, 32], 32
LEVELS = ["E", "D", "D+", "C-", "C", "C+", "A/B"]


def points(x, table):
    x = pd.to_numeric(x, errors="coerce")
    return x.clip(upper=len(table) - 1).map(dict(enumerate(table)))


def amai(work):
    data = work / "Bases de datos"
    c = pd.read_csv(data / "concentradohogar.csv", low_memory=False)[KEY + ["factor", "educa_jefe", "ocupados"]]
    h = pd.read_csv(data / "hogares.csv", low_memory=False)
    v = pd.read_csv(data / "viviendas.csv", low_memory=False)[["folioviv", "bano_comp", "cuart_dorm"]]
    pick = "num_pickup" if "num_pickup" in h else "num_pick"
    h = h[KEY + ["conex_inte", "num_auto", "num_van", pick]].apply(pd.to_numeric, errors="coerce")
    b = c.merge(h, on=KEY, validate="1:1").merge(v, on="folioviv", how="left", validate="m:1")
    assert len(b) == len(c)
    cars = b[["num_auto", "num_van", pick]].sum(axis=1, skipna=False)
    b["nse_points"] = (pd.to_numeric(b["educa_jefe"], errors="coerce").map(SCHOOL)
                       + points(b["bano_comp"], BATH) + points(cars, CARS)
                       + points(b["ocupados"], WORK) + points(b["cuart_dorm"], BEDS)
                       + b["conex_inte"].map({1: INTERNET, 2: 0}))
    b["nse"] = pd.cut(b["nse_points"], [-1, 47, 94, 115, 140, 167, 201, 300], labels=LEVELS)
    return b


def check_amai(b):
    pub = [8.7, 25.4, 14.9, 16.4, 15.3, 12.0, 7.3]
    print("\n== AMAI levels 2022, share of households ==")
    print("households without a score:", int(b["nse_points"].isna().sum()), "| zero points:", int((b["nse_points"] == 0).sum()))
    w = b.groupby("nse", observed=False)["factor"].sum()
    for level, ours, p in zip(LEVELS, 100 * w / w.sum(), pub):
        print(f"{level:4s} ours {ours:5.2f}%   published {p}%")


if __name__ == "__main__":
    year = int(sys.argv[1])
    temporary = len(sys.argv) < 3
    work = Path(tempfile.mkdtemp() if temporary else sys.argv[2]).resolve()
    try:
        p = official_income(year, work)
        check_income(year, p)
        if year == 2022:
            b = amai(work)
            check_amai(b)
            p = p.merge(b[KEY + ["nse_points", "nse"]], on=KEY, validate="1:1")
        OUT.mkdir(parents=True, exist_ok=True)
        p.to_csv(OUT / f"households_{year}.csv", index=False)
    finally:
        if temporary:
            shutil.rmtree(work)
