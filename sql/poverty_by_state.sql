-- Income poverty by state and by sex of the household head, Mexico 2024.
-- Counts people, not households. Runs on SQLite; sql/run.py loads the tables and checks the result.
--
-- person     one row per person              (ENIGH, poblacion)
-- household  one row per household           (ENIGH, concentradohogar)
-- income     official income per household   (code/01_reproduce.py)
-- state      state code and name

WITH poverty_line (rural, pesos) AS (
    -- August 2024 monthly income poverty lines, per person
    VALUES (0, 4564.97), (1, 3296.92)
),

member AS (
    -- Guests (700s) and live-in domestic workers (400s) are not household members
    SELECT folioviv, foliohog
    FROM person
    WHERE parentesco NOT BETWEEN 400 AND 499
      AND parentesco NOT BETWEEN 700 AND 799
),

household_poverty AS (
    SELECT h.folioviv,
           h.foliohog,
           h.ubica_geo / 1000 AS state_code,      -- the last three digits are the municipality
           h.sexo_jefe = 2    AS woman_head,
           h.factor           AS weight,          -- how many households this one stands for
           i.ictpc < l.pesos  AS poor
    FROM household h
    JOIN income i USING (folioviv, foliohog)
    JOIN poverty_line l ON l.rural = i.rururb
),

state_total AS (
    SELECT p.state_code,
           COUNT(DISTINCT p.folioviv || '-' || p.foliohog)           AS households_surveyed,
           SUM(p.weight)                                             AS people,
           SUM(p.weight * p.poor)                                    AS poor_people,
           SUM(p.weight * p.poor) FILTER (WHERE p.woman_head) * 100.0
               / SUM(p.weight) FILTER (WHERE p.woman_head)           AS woman_head_pct,
           SUM(p.weight * p.poor) FILTER (WHERE NOT p.woman_head) * 100.0
               / SUM(p.weight) FILTER (WHERE NOT p.woman_head)       AS man_head_pct
    FROM household_poverty p
    JOIN member USING (folioviv, foliohog)        -- one row per person from here on
    GROUP BY p.state_code
)

SELECT s.name                                                        AS state,
       t.households_surveyed,
       ROUND(100.0 * t.poor_people / t.people, 1)                    AS poor_pct,
       ROUND(100.0 * SUM(t.poor_people) OVER () / SUM(t.people) OVER (), 1) AS national_pct,
       ROUND(100.0 * t.poor_people / SUM(t.poor_people) OVER (), 1)  AS share_of_all_poor_pct,
       ROUND(t.woman_head_pct, 1)                                    AS poor_pct_woman_head,
       ROUND(t.man_head_pct, 1)                                      AS poor_pct_man_head
FROM state_total t
JOIN state s ON s.code = t.state_code
ORDER BY 1.0 * t.poor_people / t.people DESC;
