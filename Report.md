# Who gets wrongly left out when an algorithm decides who is poor?

Frida Ibarra, December 2026

## Summary

- **AMAI's household score leaves out 43.3% of poor people in Mexico** if a programme uses it to choose who gets in. AMAI designed the score for market research, not for this.
- **One extra question helps more than machine learning (ML).** Asking how many people live in the home, and refitting the rule, cuts that to 35.0%.
- **ML adds little with short forms.** With the same 15 questions, it leaves out 0.7 points fewer than a simple regression.
- **The fix has a cost.** Poor people in homes of five or more are left out less often (52% to 25%). Those in homes of one or two are left out far more often (15% to 67%).
- **No rule gets close to zero.** The best one leaves out a third of poor people, so any programme using a score needs another way in.

## The problem

Cash transfer programmes often cannot check income. Many score households on easy questions, such as schooling, bathrooms or cars, and enrol the lowest scores. This is called a proxy means test.

AMAI, Mexico's association of market research agencies, publishes a well-known score of this kind. Its socioeconomic level (NSE) uses six questions: schooling of the household head, full bathrooms, cars, fixed internet, working people and bedrooms. It is public and built with Mexico's national income survey.

I simulated a programme that uses it, and asked which poor people it would leave out and what fixes that better: ML, or more questions.

## How the test works

| Step | What I did |
|---|---|
| Data | INEGI's income survey, ENIGH: 90,102 households in 2022 and 91,414 in 2024 |
| Who is poor | Income below the official income poverty line, with the official calculation: 35.4% of people in 2024 |
| Places | Each rule enrols the lowest scores until they hold 35.4% of people |
| Error | Share of poor people whose household is left out |
| Fair test | Rules are trained on 2022 and judged once on 2024, which they never saw |

Because there are as many places as poor people, the share of places that go to people who are not poor is almost the same as the error shown here.

## Which rule leaves out fewer poor people?

![Share of poor people left out by each rule](figures/all_rules.png)

| Change | Effect on poor people left out, points | 95% interval |
|---|---|---|
| Refit AMAI's six questions with a regression | -1.5 | -2.1 to -0.9 |
| **Add household size** | **-6.8** | -7.4 to -6.2 |
| Add eight more questions | -1.2 | -1.6 to -0.7 |
| Swap regression for ML, 6 questions | -0.2 | -0.6 to 0.1 |
| Swap regression for ML, 15 questions | -0.7 | -1.0 to -0.3 |

Household size matters because poverty is measured per person. AMAI's score estimates the income of the whole household. It adds points for each working person and each bedroom, so a large home can look better off than its members are.

The three rules that include household size do better than the three that do not at every programme size I tried, from 10% to 60% of people.

## Who is left out?

![Share of poor people left out by group](figures/by_group.png)

- **Household size.** AMAI's score leaves out large poor homes. Adding household size reverses the problem. Homes of one or two hold 9% of poor people, and homes of five or more hold 54%, so the total error still falls.
- **Women.** Among people with similar incomes, the 15-question ML rule leaves out poor people in homes headed by women more often, by 3.6 points (1.9 to 5.7). With AMAI's score the gap runs the other way (-4.9, -7.4 to -2.8). With AMAI's questions plus household size there is no clear gap.
- **Older people.** The ML rule also leaves out poor people more often when the head is 65 or over, by 3.9 points at similar incomes (1.2 to 6.2).
- **Indigenous and rural homes** are left out less often than others under every rule. This is probably because they more often lack the things the questions ask about. Urban poverty is harder to see: between 42% and 52% of the urban poor are left out.

## How poor are the people left out?

![Share of poor people left out by income level](figures/by_income.png)

All rules do better with the poorest, but none reaches them all. Among people with less than a quarter of the poverty line, 15% to 19% are left out. Household size does not clearly help this group: its gains are among people closer to the line.

## What this suggests for programme teams

1. **Do not use NSE on its own to choose households.** AMAI's two lowest levels, D and E, hold 25% of people and would leave out 58% of poor people.
2. **Ask how many people live in the home before paying for a more complex model.** It is the cheapest gain found here. People may have a reason to overstate it, so it needs checking.
3. **Look at small homes before adopting the new rule.** A separate cut-off or a second route for people living alone or in pairs could help. I did not test either.
4. **Ask for errors by group, not only the average.** The rule with the lowest average error is also the one that opens a gap against homes headed by women.
5. **Keep an appeals route.** Every rule tested leaves out about a third of poor people or more.

## Limits

- **This is a simulation.** It does not evaluate any real programme, and the finding is about this use of NSE, not about NSE for market research.
- **The result on household size depends on the official measure.** Mexico's formula gives little weight to what people save by sharing a home. A different formula could shrink the gain, and the harm to small homes.
- **ML was tested on 15 questions at most.** With many more variables it might gain more (see Earlier work).
- **Income poverty only.** Mexico's headline rate, 29.6% in 2024, is multidimensional and different.
- **Reported income has errors.** Some "mistakes" may come from the survey, not from the rules.
- **The survey changed between years.** The 2022 sample came from the 2010 census and the 2024 sample from the 2020 census. Poverty also fell. The test cannot show how fast a rule goes out of date.
- **Intervals cover sampling only.** They leave out the uncertainty from training the models.
- **Nothing here is causal.** It shows who is left out, not why.

## Method

- **Official figures first.** I ran the official poverty programs on the survey files. All households match the published results in both years. AMAI's levels also match its published shares for 2022.
- **Rules.** AMAI's 2024 points, unchanged. AMAI's 2026 rule was fitted on the 2024 survey, so using it would spoil the test. The others predict the log of official income: a linear regression with one term per answer, and gradient boosting, tuned within 2022.
- **The 15 questions.** AMAI's six, plus household size, children aged 12 or under, people aged 65 or over, floor, piped water, cooking fuel, fridge, washing machine and size of the town.
- **Not used to score anyone:** income, spending, transfers, sex of the head and Indigenous identity. In 2022, adding the last two did not change the total error.
- **Ties.** Homes tied at the cut-off get the same chance of a place.
- **No bathroom answer.** Homes without a toilet are not asked about bathrooms. They count as having none.
- **Groups.** A home is Indigenous if the head or partner speaks an Indigenous language. Results by self-identification point the same way.
- **Similar incomes.** Gaps between groups are averaged over ten income levels among poor people.
- **Intervals.** 500 resamples of the survey's sampling areas.

**Changes made along the way**
- My first design counted places in people and errors in households, which rewards rules that pick small homes. After seeing the 2022 results, and before opening 2024, I changed both to people. Counted in households, the order of the rules is the same.
- I added the rule with household size at the same point, because 2022 showed that one question doing most of the work.
- After freezing the rules, I allowed for one 2024 home with a blank bathroom answer. No error had been computed yet.

## Earlier work

| Study | What it found | Against this one |
|---|---|---|
| [Noriega and others, 2018](https://data.bloomberglp.com/company/sites/2/2018/09/algorithm-fairness-efficiency_.pdf), Mexico, Ecuador and Costa Rica | In Mexico, poor elderly households were 2.2 times as likely to be left out as poor nuclear families | Their comparison is by family type, so it is not the same gap |
| [Noriega Campero, 2019](https://www.media.mit.edu/publications/human-and-artificial-intelligence-in-decision-systems-for-social-development/), chapter 4, Colombia and Costa Rica | ML cut the error by 20% in Colombia and 32% in Costa Rica, and helped every group | Here ML cuts it by about 2% with 15 questions |

Why might ML help so much more there? That study fed it features built from the full survey, such as people per room and patterns across members. I gave both methods the same 15 simple answers, which is closer to a short form. The two results can both be true: ML may need richer data to pay off.

The 2019 study also found poor urban homes left out more often in Colombia, and poor people living alone in Costa Rica. The urban gap appears here under every rule, and the gap for small homes appears once a rule asks household size. The measures differ, though: that study gave each group as many places as it had poor households. It had already checked errors by sex of the head and family size, and tested a later year, so those ideas are not new. What I add is the audit of AMAI's score and the test of household size as a single added question. Neither turned up in earlier work, but this was not a systematic review.

The 2019 chapter appears to be the basis of a [2020 paper](https://doi.org/10.1145/3351095.3375784). This comparison uses the chapter, because the full paper was not accessible.

## Sources

INEGI, *Encuesta Nacional de Ingresos y Gastos de los Hogares* (ENIGH), [2022](https://www.inegi.org.mx/programas/enigh/nc/2022/) and [2024](https://www.inegi.org.mx/programas/enigh/nc/2024/). Poverty programs from [CONEVAL, 2022](https://www.coneval.org.mx/Medicion/MP/Paginas/Programas_BD_2022.aspx) and [INEGI, 2024](https://www.inegi.org.mx/desarrollosocial/pm/). Score from [AMAI, 2024 note](https://amai.org/descargas/NOTA_METODOLOGICA_NSE_AMAI_2024_v6.pdf). I recoded and combined the survey data. None of these institutions endorses this analysis.
