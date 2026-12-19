"""Download the source files: ENIGH 2022 and 2024 (INEGI) and the two official poverty programs. About 403 MB.

Run from the project folder. Files already there are kept.
    python code/00_download.py
"""
import zipfile
from pathlib import Path
from urllib.request import urlretrieve

ENIGH = "https://www.inegi.org.mx/contenidos/programas/enigh/nc/{0}/microdatos/enigh{0}_ns_{1}_csv.zip"
TABLES = ["viviendas", "hogares", "poblacion", "concentradohogar", "trabajos", "ingresos", "ingresos_jcf",
          "gastoshogar", "gastospersona"]
PROGRAMS = {
    2022: "https://www.coneval.org.mx/Medicion/MP/Documents/MMP_2022/Programas_calculo/Python_MMP_2022.zip",
    2024: "https://www.inegi.org.mx/contenidos/desarrollosocial/pm/doc/pm_algoritmo_python.zip"}

for year, program in PROGRAMS.items():
    folder = Path("data/raw") / str(year)
    folder.mkdir(parents=True, exist_ok=True)
    for url in [ENIGH.format(year, t) for t in TABLES] + [program]:
        target = folder / url.rsplit("/", 1)[1]
        if not target.exists():
            part = target.with_suffix(".part")
            urlretrieve(url, part)
            part.rename(target)
        if not zipfile.is_zipfile(target):
            raise SystemExit(f"{target} is not a zip file. Delete it and download it from {url}")
        print(f"{target}  {target.stat().st_size / 1e6:.1f} MB")
