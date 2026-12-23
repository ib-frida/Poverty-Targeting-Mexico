"""Run poverty_by_state.sql on ENIGH 2024 and check it against the official results.

Needs data/raw/2024 (code/00_download.py) and households_2024.csv (code/01_reproduce.py 2024).
Run from the project folder. SQLite comes with Python, so there is nothing else to install.
    python sql/run.py
"""
import sqlite3
import zipfile
from pathlib import Path

import pandas as pd

RAW, OUT = Path("data/raw/2024"), Path("data/processed")
KEY = ["folioviv", "foliohog"]
STATES = ["Aguascalientes", "Baja California", "Baja California Sur", "Campeche", "Coahuila", "Colima", "Chiapas",
          "Chihuahua", "Ciudad de México", "Durango", "Guanajuato", "Guerrero", "Hidalgo", "Jalisco",
          "Estado de México", "Michoacán", "Morelos", "Nayarit", "Nuevo León", "Oaxaca", "Puebla", "Querétaro",
          "Quintana Roo", "San Luis Potosí", "Sinaloa", "Sonora", "Tabasco", "Tamaulipas", "Tlaxcala", "Veracruz",
          "Yucatán", "Zacatecas"]  # INEGI codes 1 to 32, in order


def survey(table, columns):
    return pd.read_csv(RAW / f"enigh2024_ns_{table}_csv.zip", usecols=KEY + columns)


def official():
    """State rates from INEGI's own results file, which has one row per person."""
    with zipfile.ZipFile(RAW / "pm_algoritmo_python.zip") as z:
        name = next(n for n in z.namelist() if n.endswith("pobreza_24.csv"))
        with z.open(name) as f:
            d = pd.read_csv(f, usecols=["ent", "factor", "plp"])
    poor = (d["plp"] * d["factor"]).groupby(d["ent"]).sum()
    people = d.groupby("ent")["factor"].sum()
    return (100 * poor / people).rename(lambda e: STATES[int(e) - 1]), 100 * poor.sum() / people.sum()


with sqlite3.connect(":memory:") as db:
    survey("poblacion", ["numren", "parentesco"]).to_sql("person", db, index=False)
    survey("concentradohogar", ["ubica_geo", "factor", "sexo_jefe"]).to_sql("household", db, index=False)
    pd.read_csv(OUT / "households_2024.csv", usecols=KEY + ["rururb", "ictpc"]).to_sql("income", db, index=False)
    pd.DataFrame({"code": range(1, 33), "name": STATES}).to_sql("state", db, index=False)
    for t in ("person", "household", "income"):
        db.execute(f"CREATE INDEX {t}_key ON {t} (folioviv, foliohog)")
    result = pd.read_sql(Path(__file__).with_name("poverty_by_state.sql").read_text(encoding="utf-8"), db)

published, national = official()
gap = (result.set_index("state")["poor_pct"] - published).abs()
assert len(result) == 32 and gap.notna().all()
assert gap.max() <= 0.051, gap.nlargest(3)                       # equal once rounded to one decimal
assert abs(result["national_pct"].iloc[0] - national) <= 0.051
result.to_csv(OUT / "poverty_by_state_2024.csv", index=False, encoding="utf-8")
print(result.to_string(index=False))
print(f"\nAll 32 states match the official results. National: {national:.1f}%. Largest difference: {gap.max():.3f} points.")
