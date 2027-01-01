# Poverty targeting in Mexico

**An audit of six rules for choosing poor households, for teams that run social programmes: a public six-question score leaves out 43.3% of poor people, and a refitted rule that also asks household size leaves out 35.0%.**

[Notebook with results](main.ipynb) · [Full report](Report.md) · [Summary data](data/processed) · [My portfolio](https://fridaibarra.me/?utm_source=github&utm_medium=referral&utm_campaign=github-readme)

<img src="figures/all_rules.png" width="560" alt="Dot chart of the share of poor people each rule leaves out in 2024. AMAI points, 6 questions: 43.3%. Regression, same 6 questions: 41.8%. Machine learning, same 6 questions: 41.6%. Regression, 6 questions plus household size: 35.0%. Regression, 15 questions: 33.9%. Machine learning, 15 questions: 33.2%.">

*Poor people left out, 2024, with 95% intervals. OLS: simple regression. ML: machine learning.*

## The problem

Cash transfer programmes often cannot check income, so many choose households with a short score.
In Mexico, a well-known public score comes from AMAI, the market research association. It was not designed for this.

## Question

If a programme chose households with AMAI's score, which poor people would it leave out, and what reduces that error more: machine learning or extra questions?

## Data

| Source | Used for | Broken down by |
|---|---|---|
| INEGI income survey (ENIGH) 2022 | Training the rules | 90,102 households |
| INEGI income survey (ENIGH) 2024 | Testing the rules | 91,414 households, by group, income level and state |
| Official poverty programs (CONEVAL, INEGI) | Deciding who is poor | Rural and urban poverty lines |
| AMAI's published points | Baseline score | 6 questions |

The groups are household size, sex and age of the head, Indigenous language, and rural or urban.

## Method

```mermaid
%%{init: {"flowchart": {"rankSpacing": 20, "padding": 8}}}%%
flowchart LR
  A[Match<br/>official<br/>rates] --> B[Train<br/>rules on<br/>2022]
  B --> C[Freeze<br/>the<br/>rules]
  C --> D[Test<br/>rules on<br/>2024]
```

Each rule gives places to the lowest scores until they hold 35.4% of people, the official income poverty rate for 2024. The error is the share of poor people whose household gets no place.

AMAI's points are the baseline, used unchanged. The other five rules predict income with a linear regression or gradient boosting (the ML here), from 6, 7 or 15 questions. Intervals come from 500 resamples of the survey's sampling areas.

## Main findings

1. **AMAI's score leaves out 43.3% of poor people.** That is the error if a programme used it alone.
2. **Household size helps more than ML.** Adding that one question to the regression cuts the error by 6.8 points. Swapping the regression for ML cuts it by 0.7 points with 15 questions, and shows no clear gain with six.
3. **The new rule moves the error to small homes.** In homes of one or two people, the share of poor people left out rises from 15% to 67%. In homes of five or more, it falls from 52% to 25%.
4. **The most accurate rule has its own gap.** At similar incomes, ML with 15 questions leaves out poor people in homes headed by women more often, by 3.6 points (1.9 to 5.7).

| Rule | Poor people left out | Against baseline, points |
|---|---:|---:|
| AMAI points, 6 questions (baseline) | 43.3% (42.4 to 44.0) | 0 |
| Regression, same 6 questions | 41.8% (41.0 to 42.6) | -1.5 (-2.1 to -0.9) |
| ML, same 6 questions | 41.6% (40.6 to 42.4) | -1.7 (no interval) |
| Regression, 6 + household size | 35.0% (34.3 to 35.7) | -8.3 (-8.9 to -7.6) |
| Regression, 15 questions | 33.9% (33.0 to 34.6) | -9.4 (-10.1 to -8.8) |
| ML, 15 questions | 33.2% (32.4 to 33.8) | -10.1 (no interval) |

Brackets show 95% intervals. The project does not compute one for ML against the baseline. With six questions, the difference between ML and the regression is not statistically significant: -0.2 points (-0.6 to 0.1).

The estimates also match a second calculation with R's `survey` package. State poverty rates, worked out in SQL, match the official results for all 32 states.

## Limits

- This is a simulation with survey data. It does not evaluate any real programme.
- The results show who is left out. They do not explain why.
- Even the best rule leaves out about a third of poor people.
- The result on household size depends on Mexico's official income formula. A different formula could shrink the gain, and the harm to small homes.
- ML had 15 questions at most. It might gain more from richer data.
- Reported income has errors, so some "mistakes" may come from the survey.
- Intervals cover sampling only, not the uncertainty from training the rules.

## What the code never does

- Use income, spending, transfers, sex of the head or Indigenous identity as an input to any of the six rules.
- Refit a rule on 2024. If a model file does not match its saved fingerprint, the test stops with an error.
- Break ties by hand. Homes tied at the cut-off get the same chance of a place.
- Save household records where git would publish them. They stay on your computer.

## Run it

Tested on Ubuntu 24.04 with Python 3.11. On Windows, activate with `.venv\Scripts\activate`.

Set up, then open the results. This needs no survey download:

```bash
git clone https://github.com/ib-frida/Poverty-Targeting-Mexico.git
cd Poverty-Targeting-Mexico
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
# Tables and charts, from the summary data
jupyter notebook main.ipynb
```

Get the survey and the official poverty programs. The script skips files you already have:

```bash
# About 403 MB, in data/raw/
python code/00_download.py
```

Repeat the 2024 test with the frozen rules (about 6 minutes on 4 cores):

```bash
# Official poverty rates, checked against INEGI
python code/01_reproduce.py 2024
# Errors for every rule and group
python code/03_errors.py 2024
# Errors by income level
python code/05_income_steps_2024.py
# Poverty by state, checked against INEGI
python sql/run.py
```

Check the main estimates in R:

```bash
# On other systems: install.packages("survey") in R
sudo apt-get install r-base-core r-cran-survey
# Stops if R and Python disagree
Rscript r/exclusion_survey.R
```

Optional: train the rules again on 2022 (about 40 minutes). This replaces the frozen files in `models/`:

```bash
# Official rates and AMAI levels for 2022
python code/01_reproduce.py 2022
# Trained rules, in models/
python code/02_train_2022.py
# Errors for 2022
python code/03_errors.py 2022
# Which added questions help
python code/04_which_questions_2022.py
```

Tables go to `data/processed/`. Charts go to `figures/` when you run the notebook.

## How AI was used

I proposed testing AMAI's score. The analysis, code and text were built with AI assistance.

## Credits and licence

By Frida Ibarra, [frida@fridaibarra.me](mailto:frida@fridaibarra.me), December 2026.

Source: INEGI, ENIGH [2022](https://www.inegi.org.mx/programas/enigh/nc/2022/) and [2024](https://www.inegi.org.mx/programas/enigh/nc/2024/), under INEGI's [terms of free use](https://en.www.inegi.org.mx/contenidos/inegi/doc/terminos_info_t.pdf). I recoded the answers and combined them into summary tables. The poverty programs belong to CONEVAL and INEGI, and the score to [AMAI](https://amai.org/descargas/NOTA_METODOLOGICA_NSE_AMAI_2024_v6.pdf), whose [published points](https://www.amai.org/descargas/CUESTIONARIO_AMAI_2022.pdf) are used unchanged. None of them endorses this analysis.

Code: [MIT Licence](LICENSE). It does not cover the survey data, the official programs or AMAI's score.
