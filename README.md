# How did starting a job change my daily life?

**DSA 210 – Term Project · Neval Mutay**

On **12 August 2026** I started a part-time job at Turkish Airlines (THY). Two days a week I drive to the office in Florya; on the other weekdays I go to school (Sabancı University, Tuzla).
This project uses **my own data**: phone step counts, Spotify history and the office turnstile records. With them I measure how this change reshaped my everyday rhythm: how much I walk, when I move, and when I listen to music.

> **Data coverage:** steps until **20 Dec 2026**, work days until **21 Dec 2026**, Spotify until **22 Dec 2026**.

---

## TL;DR – what I found

| Question | Answer | Evidence |
|---|---|---|
| Do I walk less since the job? | **Probably a bit, but the evidence is weak.** | Raw drop 4,790 → 4,274 steps/day (*p* = 0.01). Adjusting for daylight and weekends (matching, weighting, outcome model) still gives about −800 steps/day. But vs. the *same months last year* the drop is smaller (−498) and **not significant** (*p* = 0.28), and in the regression the 95% CI includes 0. |
| Do office days look different? | **Yes, completely: different rhythm, more music.** | Hourly profiles; music on office days 114 vs 38 min (*p* < 0.001) |
| Is commuting the reason I listen to music? | **Yes.** | 51% of office days have music between 06–09, vs 2% of school days and 0% of weekends (χ² *p* < 10⁻⁹) |
| Is an office day just one day? | **No, it's a 36-hour cycle.** | The evening before, I drive to my cousin's in Kağıthane (music 19–23h: 61 vs 0 min, *p* < 10⁻⁷); ~37 min drive to Florya; ~66 min drive back to campus |
| Can an algorithm find my office days? | **Yes, easily. Predicting *tomorrow* is harder, but possible.** | k-means (k=2) puts 32/35 office days in a 97%-pure cluster (ARI = 0.86); classifiers: F1 ≈ 0.96–0.99 for "today", best F1 = 0.75 for "tomorrow" |
| Can I forecast my steps? | **Only roughly.** | Best December forecast (weekday average) has MAE ≈ 1,130 steps/day; the weekly rhythm is weak (ACF at lag 7 = 0.12) |

**The most interesting lesson:** with data up to November, "I walk less since the job" looked clearly significant. With six more weeks of data and a same-season comparison, the effect became smaller and no longer significant. **More data changed my conclusion**, and I report that instead of the first result.

---

## Hypotheses and decisions

All tests are two-sided with significance level α = 0.05. Hypotheses 1–4 are the main questions, so their p-values are Bonferroni-corrected (× 4).

| # | H₀ (null hypothesis) | Hₐ (alternative) | Test | p | p (Bonferroni) | Decision |
|---|---|---|---|---|---|---|
| 1 | Daily steps since the job have the same distribution as in the year before | They differ | Mann-Whitney U | 0.010 | 0.041 | Reject H₀ |
| 2 | Office days and school days have the same distribution of steps | They differ | Mann-Whitney U | 0.17 | 0.67 | Fail to reject H₀ |
| 3 | Office days and school days have the same distribution of music minutes | They differ | Mann-Whitney U | 3.4 × 10⁻⁷ | 1.4 × 10⁻⁶ | Reject H₀ |
| 4 | Music between 19–23h is the same on the evening before an office day and on a normal school evening | They differ | Mann-Whitney U | 1.1 × 10⁻⁷ | 4.3 × 10⁻⁷ | Reject H₀ |

Supporting tests:

| H₀ (null hypothesis) | Test | p | Decision |
|---|---|---|---|
| Since the job, steps are the same as in the *same months last year* | Mann-Whitney U | 0.28 | Fail to reject H₀ |
| Office days, school days and weekends have the same distribution of steps | Kruskal-Wallis | 0.015 | Reject H₀ |
| Listening to music between 06–09 is independent of the day type | Chi-square test of independence | 3.6 × 10⁻¹⁰ | Reject H₀ |
| The daily step series has a unit root (is not stationary) | ADF test | < 0.001 | Reject H₀ |

Rejecting H₀ for Hypothesis 1 does not by itself show that the job *caused* the drop: the same-months comparison fails to reject H₀, and section 8 looks at the causal question.

---

## 1. Steps: before vs after the job

![Steps before vs after](figures/01_steps_before_after.png)

![Steps by day type](figures/06_steps_by_day_type.png)

- Since the job: median **4,274** steps/day vs **4,790** in the year before (Mann-Whitney U *p* = 0.010, still < 0.05 after Bonferroni). The mean difference is −791 steps/day (95% CI [−1,241, −341]), so on its own this comparison says I walk less. But it ignores the season, see the next point.
- **Seasonality check:** compared with the *same calendar window last year* (12 Aug – 20 Dec 2025, median 4,555) the difference is smaller (−498 steps/day in means) and **not significant** (*p* = 0.28).
- **Kruskal-Wallis** across day types is significant (*p* = 0.015), but the real difference is that **weekends are the laziest** (median 3,560). Office days (4,234) and school days (4,786) do not differ significantly (*p* = 0.17).

## 2. Regression: what really drives my step count?

![Regression](figures/07_regression_steps.png)

Linear regression of daily steps (n = 462 days) on: job period, office day, weekend, exam window (exam day + 2 days before), **hours of daylight** in Istanbul (computed astronomically) and a time trend.

| Variable | Effect (steps/day) | 95% CI | p |
|---|---|---|---|
| After job start | −884 | [−1,867, +99] | 0.08 |
| Office day | −265 | [−1,287, +757] | 0.61 |
| Weekend | −459 | [−964, +46] | 0.08 |
| Exam window | +977 | [−451, +2,406] | 0.18 |
| **Daylight (per hour)** | **+177** | **[+36, +318]** | **0.014** |

- **Daylight is the only significant predictor**: each extra hour of daylight means ~180 more steps.
- R² is only ~0.05 and cross-validated RMSE improves just 1% over predicting the mean. **Most of the day-to-day variation in my steps is noise** that none of these factors explain.

## 3. Office days have a completely different rhythm

![Hourly profile](figures/02_hourly_office_vs_other.png)

Steps peak at 07:00 (parking and getting into the office), 12:00 (lunch) and 16:00 (leaving work), and I barely move in between.

## 4. Music: the commute made me a listener

![Music and commute](figures/03_music_commute.png)

- Office days **114 min** of music vs **38 min** on school days (*p* < 0.001; mean difference +61 min, 95% CI [+37, +85]); before the job only ~7 min on weekdays.
- About **half (48%)** of office-day listening happens during driving hours.
- **Chi-square test of independence:** music between 06:00–09:00 happens on 51% of office days, 2% of school days and 0% of weekends (χ² = 43.5, dof = 2, *p* < 10⁻⁹; all expected counts ≥ 5).

## 5. An office day is a 36-hour cycle

![Office day cycle](figures/04_office_day_cycle.png)

The evening before an office day I drive from campus to my cousin's in Kağıthane; in the morning I drive ~37 min to Florya (median of 23 mornings); after work I go to a mall, then drive ~66 min back to campus (20 evenings). Music between 19–23h: **61 min** the evening before an office day vs **0 min** on a normal school evening (*p* < 10⁻⁷).

## 6. Machine learning

### Clustering and dimensionality reduction (unsupervised)

![Clustering](figures/05_clustering_and_model.png)

![Clustering methods and t-SNE](figures/10_clustering_methods_tsne.png)

Each day is described by 12 features: steps and music minutes in six 4-hour blocks.

| Method | Result |
|---|---|
| **K-means (k=2)** | Puts **32 of 35** office days in one cluster that is 97% office days (ARI = 0.86) |
| Hierarchical (Ward, k=2) | Splits the days differently (ARI = 0.37): office days end up mixed with evenings-before-office |
| DBSCAN | Fails: one big cluster + noise. The data has no dense, separated blobs. |
| Silhouette / elbow | Silhouette is highest around k = 6, but the elbow is not sharp; at k = 6 one cluster is 95% office days (18 of them) |
| PCA vs t-SNE | PC1 + PC2 explain only 34% of the variance, yet office days already separate along PC1; t-SNE separates them even more clearly |

### Classification (supervised)

![Classification and chi-square](figures/09_classification_chi_square.png)

| Task | Best model | Result |
|---|---|---|
| A: *Is today an office day?* | logistic regression / random forest | F1 = 0.99, Cohen's κ = 0.98. Too easy: the early-morning activity gives it away |
| B: *Will tomorrow be an office day?* (from today's data only) | k-NN (k=5) | F1 = 0.75, accuracy 0.85 vs 0.70 for always guessing "no", Cohen's κ = 0.65 (substantial agreement beyond chance) |

Task B is the honest test: the evening drive to my cousin's (music after 20:00) is the strongest hint, but on some evenings I drive without Spotify, so even the best model misses about a quarter of them. Cohen's κ is useful here because accuracy alone looks good even for a model that always says "no" (0.70), while its κ is 0. With more data (December), Task B improved from F1 = 0.50 to 0.75.

## 7. Time series: can I forecast my December?

![Time series](figures/08_time_series_forecast.png)

- **Autocorrelation:** significant at lag 1 (0.22), lag 7 (0.12) and lag 14 (0.16), so there is a weak weekly rhythm.
- I trained on data up to **20 Nov** and forecast **5–20 Dec**. 21 Nov – 4 Dec has no step records, so the gap works as a natural train/test split.

| Method | MAE | RMSE |
|---|---|---|
| Weekday average of last 8 weeks | **1,134** | 1,456 |
| Mean of last 8 weeks | 1,141 | **1,409** |
| ARIMA(1,0,1) | 1,228 | 1,521 |
| SARIMA(1,0,1)(1,0,1,7) | 1,255 | 1,566 |
| Day-type average (uses my known office schedule) | 1,281 | 1,535 |
| Seasonal naive (same weekday last week) | 2,091 | 2,479 |
| Naive (last value) | 3,214 | 3,507 |

- **ADF test:** statistic = −8.75, *p* < 0.001, so the series is stationary and I used *d* = 0 in ARIMA.
- **Result:** the simple averages are as good as the models. SARIMA's forecast quickly becomes a flat line at the average, which fits the weak weekly pattern in the ACF. My step count is just not very predictable from its own past. Knowing my work schedule does *not* help either.

## 8. Causal inference: did the job *cause* the drop?

![Causal inference](figures/11_causal_matching.png)

"Since the job" days are mostly autumn days with less daylight, and daylight affects how much I walk (section 2). So daylight is a **confounder**: the naive before/after comparison mixes up the job with the season. Following the causal inference lecture, I estimated a **propensity score** (logistic regression of "since the job" on daylight hours and weekend) and used it in three ways:

| Method | Effect of the job (steps/day) |
|---|---|
| Naive comparison (difference in means) | −791 |
| **Matching** (each day paired with the day from the other period with the closest propensity score, 1-NN) | −881 |
| Inverse propensity weighting (IPW) | −870 |
| Outcome model (one regression per group) | −764 |

- **Balance check:** before weighting, daylight is clearly unbalanced between the two periods (|SMD| = 0.44); after weighting it is close to balanced (0.12, the usual target is below 0.1). Weekends were already balanced.
- **Result:** all three adjusted methods agree on roughly **−800 steps/day**, so **daylight does *not* explain the drop**. The job effect survives the adjustment.
- **But** the same-months-last-year comparison (section 1) gives a smaller, non-significant drop. Something else about autumn, that daylight does not capture, also lowers my steps: most likely the **start of the semester**, which I could not measure. This is an **unmeasured confounder**, so I cannot claim that the job alone caused the whole drop.

---

## Data sources (all personal)

| Source | What it contains | How I got it |
|---|---|---|
| **Apple Health** | Step count, walking distance, flights climbed (iPhone, 2017–2026) | Health app → Profile → *Export All Health Data* |
| **THY turnstile records** | Office entry/exit times for every day I went to work (39 days) | Exported from the company attendance system |
| **Spotify** | Full extended streaming history, Aug 2019 – 23 Dec 2026 (86k plays) | spotify.com → Account privacy → *Extended streaming history* |
| **My exam calendar** | Dates of my midterms this semester | Written down by me (`data/processed/exams.csv`) |
| **Daylight hours** | Hours of daylight in Istanbul per day | Computed with the standard sunrise equation (no external data needed) |

**Data cleaning decisions**
- Only **iPhone** step records are used; Apple Watch records are excluded to avoid double counting.
- Days with fewer than 300 steps are treated as "phone not carried" and dropped.
- **21 Nov – 4 Dec 2026 has no step records at all** (other phone sensors were still recording, so it was a recording problem, not inactivity). These days are excluded.
- **Trips abroad are excluded**, detected from the country Spotify records for each play (plus one Berlin trip I added manually), see `data/processed/travel_days.csv`.
- An earlier version filled 9 Nov – 22 Dec from Spotify's shorter *Account data* export; once the full export arrived it was replaced. Both gave identical results, a useful check that the timestamps were handled correctly.
- For the office-day cycle, the comparison group only uses school days that did **not** follow an office day.

## Course topics covered

| Topic | Where |
|---|---|
| EDA & visualization | sections 1, 3, 4, 5 |
| Hypothesis testing (Mann-Whitney, Kruskal-Wallis, effect sizes with 95% CIs, Bonferroni) | sections 1, 4, 5 · `analysis/06_*` |
| Chi-square test of independence | section 4 · `analysis/09_*` |
| Regression (OLS, CIs, cross-validated R²/RMSE/MAE, residuals) | section 2 · `analysis/07_*` |
| Classification (logistic, k-NN, decision tree, random forest, precision/recall/F1, confusion matrix, Cohen's κ) | section 6 · `analysis/09_*` |
| Clustering (k-means, hierarchical, DBSCAN, elbow, silhouette) | section 6 · `analysis/05_*`, `analysis/10_*` |
| Dimensionality reduction (PCA, t-SNE) | section 6 · `analysis/10_*` |
| Time series (ACF, moving average, naive / seasonal naive, ADF test, ARIMA, SARIMA, train/test forecast) | section 7 · `analysis/08_*` |
| Causal inference (confounders, propensity score, matching, IPW, outcome model, balance/SMD) | section 8 · `analysis/11_*` |

## Limitations
- **Small samples:** 39 office days in total (34 with step data, 35 with both steps and music); about 4 months since the job.
- **Confounders:** the job started together with the semester, autumn and driving more. The regression and the causal analysis (section 8) control for daylight and weekends, but not for the semester, weather, mood or sleep.
- **Spotify is not my only audio source:** about half of the office mornings have no Spotify activity (radio or silence), so music-based commute times use only the days with data.
- **Steps depend on carrying the phone** and on the phone recording correctly (see the 2-week gap).

## Data ethics & privacy
- All data is mine and used with my consent; no data about other people is included.
- Raw exports are **not** in this repository (see `.gitignore`). Only the processed tables needed to reproduce the analysis are shared.
- Building/gate names are removed from the work records, IP addresses from the Spotify data, and **no health data other than activity (steps/distance)** is used, even though my Apple Health export contains much more.

## Repository structure

```
├── data/
│   ├── raw/            # original exports (NOT committed)
│   └── processed/      # cleaned tables + result tables (*_results.csv, regression_*.csv, ...)
├── src/                # scripts that turn raw exports into processed tables
├── analysis/           # 01-11 analysis + figure scripts (common.py / style.py are shared helpers)
└── figures/            # generated charts
```

## How to reproduce

```bash
pip install -r requirements.txt
# run from the repository root
for f in analysis/0*.py analysis/1*.py; do python "$f"; done
```
