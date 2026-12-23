# Share of poor people each rule leaves out in 2024, re-estimated with R's survey package.
#
# An independent check of code/03_errors.py: the same rules and data, with the margins of error
# worked out in two ways.
#   formula    the survey design's own variance formula, with the cut-off score taken as given
#   bootstrap  sampling areas are redrawn and the cut-off is recalculated each time, as in Python
#
# Needs households_2024.csv and scores_2024.csv in data/processed (steps 2 to 7 of the README).
# Run from the project folder:  Rscript r/exclusion_survey.R

library(survey)

PLACES <- 0.354  # share of people with a place: the official poverty rate
RULES <- c("AMAI points", "OLS, short", "Boosting, short", "OLS, short + size", "OLS, long", "Boosting, long")
CHANGE <- "OLS, short + size minus AMAI points"
OUT <- "data/processed"

read <- function(file, ...) read.csv(file.path(OUT, file), check.names = FALSE, ...)
d <- merge(read("households_2024.csv")[c("folioviv", "foliohog", "est_dis", "upm", "factor", "tot_integ", "plp")],
           read("scores_2024.csv"), by = c("folioviv", "foliohog"))
stopifnot(nrow(d) == nrow(read("scores_2024.csv")), !anyNA(d))
d$people <- d$factor * d$tot_integ
poor <- d$plp == 1

# The lowest scores get a place until the places run out. Households tied at the cut-off share the
# places that are left. Returns the chance of being left out.
selector <- function(score) {
  score <- round(score, 10)
  level <- match(score, sort(unique(score)))
  by_score <- order(level)
  last <- cumsum(tabulate(level))
  function(w) {
    filled <- cumsum(unname(w)[by_score])[last]
    before <- c(0, head(filled, -1))
    mass <- filled - before
    mass[mass == 0] <- 1
    out <- 1 - (PLACES * filled[length(filled)] - before) / mass
    out[out < 0] <- 0
    out[out > 1] <- 1
    out[level]
  }
}
selectors <- lapply(d[RULES], selector)
left_out <- paste0("out", seq_along(RULES))
d[left_out] <- lapply(selectors, function(s) s(d$people))

# Sampling areas (upm) within strata (est_dis). Weights count people, not households.
design <- svydesign(ids = ~upm, strata = ~est_dis, weights = ~people, data = d)

# 1. Formula
formula_based <- svymean(reformulate(left_out), subset(design, plp == 1))
formula_change <- svycontrast(formula_based, setNames(c(-1, 1), left_out[match(c("AMAI points", "OLS, short + size"), RULES)]))

# 2. Bootstrap
set.seed(42)
replicates <- as.svrepdesign(design, type = "subbootstrap", replicates = 500)
exclusion <- function(w, data) {
  w_poor <- w * poor
  out <- vapply(selectors, function(s) sum(s(w) * w_poor), numeric(1)) / sum(w_poor)
  c(out, out[["OLS, short + size"]] - out[["AMAI points"]])
}
bootstrap <- withReplicates(replicates, exclusion)

result <- data.frame(
  rule = c(RULES, CHANGE),
  value = 100 * c(coef(formula_based), coef(formula_change)),
  formula_se = 100 * c(SE(formula_based), SE(formula_change)),
  bootstrap_se = 100 * as.vector(SE(bootstrap)), row.names = NULL)
z <- qnorm(0.975)
for (m in c("formula", "bootstrap")) {
  result[[paste0(m, "_low")]] <- result$value - z * result[[paste0(m, "_se")]]
  result[[paste0(m, "_high")]] <- result$value + z * result[[paste0(m, "_se")]]
}

# Compare with the Python results
published <- rbind(
  subset(read("errors_2024.csv"), count == "people" & measure == "exclusion", c("rule", "value", "low", "high")),
  setNames(subset(read("differences_2024.csv"), count == "people" & measure == "exclusion", c("change", "value", "low", "high")),
           c("rule", "value", "low", "high")))
published <- published[match(result$rule, published$rule), ]
stopifnot(max(abs(result$value - published$value)) < 1e-6,
          max(abs(100 * as.vector(coef(bootstrap)) - published$value)) < 1e-6)
result$python_low <- published$low
result$python_high <- published$high

write.csv(result, file.path(OUT, "exclusion_survey_2024.csv"), row.names = FALSE)
print(cbind(rule = result$rule, round(result[-1], 2)), row.names = FALSE)
cat("\nAll estimates match the Python results.\n")
