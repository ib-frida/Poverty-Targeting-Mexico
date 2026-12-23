# Poverty targeting in Mexico: an audit of six selection rules

I simulated a programme that chooses households with AMAI's socioeconomic level (NSE), a public six-question score, and measured which poor people it would leave out. I then compared two ways of reducing the error: machine learning (ML) and extra questions.

## Main findings

- AMAI's score leaves out 43.3% of poor people. It was designed for market research, not for this.
- Adding one question, household size, and refitting the rule cuts that to 35.0%.
- ML adds little with short forms: 0.7 points with 15 questions, and no clear gain with six.
- The new rule is worse for small homes. The share of poor people left out in homes of one or two rises from 15% to 67%.

This is a simulation with survey data. It does not evaluate any real programme. Full findings, limits and suggestions are in [Report.md](Report.md).

![Share of poor people left out by each rule](figures/all_rules.png)

## Method in short

1. Reproduce the official income poverty rates for 2022 and 2024. All households match the published results.
2. Train the rules on the 2022 survey only, then freeze them.
3. Open the 2024 survey once, and count which poor people each rule leaves out.

## Files

| File | Content |
|---|---|
| `Report.md` | Findings, suggestions and limits |
| `main.ipynb` | Results and charts, from the summary tables |
| `code/` | Scripts, numbered in order. `audit.py` holds the shared parts |
| `sql/` | Income poverty by state and sex of the household head, in SQL, checked against the official results for all 32 states |
| `r/` | The share of poor people left out, re-estimated with R's `survey` package. It gives the same estimates as the Python code and checks their margins of error |
| `data/processed/` | Summary tables. Household files are left out |
| `models/` | Trained rules and `frozen.txt`, their fingerprints from before the test |
| `figures/` | Charts |

## Run it

The notebook needs no download:

```
pip install -r requirements.txt
jupyter notebook main.ipynb
```

To rebuild everything from the survey (about 403 MB, and about 40 minutes of computing):

```
python code/00_download.py
python code/01_reproduce.py 2022
python code/02_train_2022.py
python code/03_errors.py 2022
python code/04_which_questions_2022.py
python code/01_reproduce.py 2024
python code/03_errors.py 2024
python code/05_income_steps_2024.py
python sql/run.py
Rscript r/exclusion_survey.R
```

The last step needs R and its `survey` package: `install.packages("survey")`.

## Data credit

Source: INEGI, ENIGH [2022](https://www.inegi.org.mx/programas/enigh/nc/2022/) and [2024](https://www.inegi.org.mx/programas/enigh/nc/2024/), under INEGI's [terms of free use](https://en.www.inegi.org.mx/contenidos/inegi/doc/terminos_info_t.pdf). Changes: answers recoded and combined into summary tables. The poverty programs belong to CONEVAL and INEGI, and the NSE score to [AMAI](https://amai.org/descargas/NOTA_METODOLOGICA_NSE_AMAI_2024_v6.pdf), whose [published points](https://www.amai.org/descargas/CUESTIONARIO_AMAI_2022.pdf) are used unchanged in `code/audit.py`. None of them endorses this analysis.

## Licence

Code: MIT, see [LICENSE](LICENSE). It does not cover the survey data, the official programs or AMAI's score.
