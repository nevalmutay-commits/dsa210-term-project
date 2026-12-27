# How did starting a job change my daily life? 🚶‍♀️✈️🎧

**DSA 210 – Term Project · Neval Mutay**

On **12 August 2026** I started a part-time job at Turkish Airlines (THY). Two days a week I drive to the office in Florya; on the other weekdays I go to school (Sabancı University, Tuzla).
This project uses **my own data**: phone step counts, Spotify history and the office turnstile records. With them I measure how this change reshaped my everyday rhythm: how much I walk, when I move, and when I listen to music.

> **Data coverage:** steps until **20 Dec 2026**, work days until **21 Dec 2026**, Spotify until **22 Dec 2026**.

---

## TL;DR – what I found

| Question | Answer | Evidence |
|---|---|---|
| Do I walk less since the job? | **Probably a little, but mostly it's the season.** | Raw drop 4,790 → 4,274 steps/day (*p* = 0.01), but vs. the *same months last year* the difference is **not significant** (*p* = 0.28). In a regression that controls for daylight, the job effect is −884 steps/day with a 95% CI that includes 0. |
| Do office days look different? | **Yes, completely: different rhythm, more music.** | Hourly profiles; music on office days 114 vs 38 min (*p* < 0.001, Cohen's d = 1.05) |
| Is commuting the reason I listen to music? | **Yes.** | 51% of office days have music between 06–09, vs 2% of school days and 0% of weekends (χ² *p* < 10⁻⁹, Cramér's V = 0.62) |
| Is an office day just one day? | **No, it's a 36-hour cycle.** | The evening before, I drive to my cousin's in Kağıthane (music 19–23h: 61 vs 0 min, *p* < 10⁻⁷); ~37 min drive to Florya; ~66 min drive back to campus |
| Can an algorithm find my office days? | **Yes, easily. Predicting *tomorrow* is harder, but possible.** | k-means (k=2) puts 32/35 office days in a 97%-pure cluster (ARI = 0.86); classifiers: F1 ≈ 0.96–0.99 for "today", best F1 = 0.75 for "tomorrow" |
| Can I forecast my steps? | **Only roughly.** | Best December forecast (weekday average) has MAE ≈ 1,130 steps/day; the weekly rhythm is weak (ACF at lag 7 = 0.12) |

💡 **The most interesting lesson:** with data up to November, "I walk less since the job" looked clearly significant. With six more weeks of data and a same-season comparison, most of that effect disappeared. **More data changed my conclusion**, and I report that instead of the first result.

---

## 1. Steps: before vs after the job

![Steps before vs after](figures/01_steps_before_after.png)

![Steps by day type](figures/06_steps_by_day_type.png)

- Since the job: median **4,274** steps/day vs **4,790** in the year before (Mann-Whitney U *p* = 0.010, still < 0.05 after Bonferroni). But the effect is **small** (Cohen's d = −0.32) and the **bootstrap 95% CI** of the median difference is [−992, +104] steps, which includes 0. These two results do not contradict each other: the Mann-Whitney test compares the *whole distributions* (all ranks), while the bootstrap CI is about the *median alone*, which is noisier. Together they say: the shift is real but small and uncertain in size.
- **Seasonality check:** compared with the *same calendar window last year* (12 Aug – 20 Dec 2025, median 4,555) the difference is **not significant** (*p* = 0.28).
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
- R² is only ~0.05 and cross-validated RMSE improves just 1% over predicting the mean. **Most of the day-to-day variation in my steps is noise** that none of these factors explain. That is an honest and useful result.

## 3. Office days have a completely different rhythm

![Hourly profile](figures/02_hourly_office_vs_other.png)

Steps peak at 07:00 (parking and getting into the office), 12:00 (lunch) and 16:00 (leaving work), and I barely move in between.

## 4. Music: the commute made me a listener

![Music and commute](figures/03_music_commute.png)

- Office days **114 min** of music vs **38 min** on school days (*p* < 0.001, d = 1.05, bootstrap 95% CI of the difference [+38, +97] min); before the job only ~7 min on weekdays.
- About **half (48%)** of office-day listening happens during driving hours.
- **Chi-square test of independence:** music between 06:00–09:00 happens on 51% of office days, 2% of school days and 0% of weekends (χ² = 43.5, dof = 2, *p* < 10⁻⁹, Cramér's V = 0.62; all expected counts ≥ 5).

## 5. An office day is a 36-hour cycle

![Office day cycle](figures/04_office_day_cycle.png)

The evening before an office day I drive from campus to my cousin's in Kağıthane; in the morning I drive ~37 min to Florya (median of 23 mornings); after work I go to a mall, then drive ~66 min back to campus (20 evenings). Music between 19–23h: **61 min** the evening before an office day vs **0 min** on a normal school evening (*p* < 10⁻⁷, d = 2.8).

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
| A: *Is today an office day?* | logistic regression / random forest | F1 = 0.99, too easy: the early-morning activity gives it away |
| B: *Will tomorrow be an office day?* (from today's data only) | k-NN (k=5) | F1 = 0.75, accuracy 0.85 vs 0.70 for always guessing "no" |

Task B is the honest test: the evening drive to my cousin's (music after 20:00) is the strongest hint, but on some evenings I drive without Spotify, so even the best model misses about a quarter of them. With more data (December), Task B improved from F1 = 0.50 to 0.75.

## 7. Time series: can I forecast my December?

![Time series](figures/08_time_series_forecast.png)

- **Autocorrelation:** significant at lag 1 (0.22), lag 7 (0.12) and lag 14 (0.16), so there is a weak weekly rhythm.
- I trained on data up to **20 Nov** and forecast **5–20 Dec**. 21 Nov – 4 Dec has no step records, so the gap works as a natural train/test split.

| Method | MAE | RMSE |
|---|---|---|
| Weekday average of last 8 weeks | **1,134** | 1,456 |
| Mean of last 8 weeks | 1,141 | 1,409 |
| Holt-Winters (additive, weekly season) | 1,201 | **1,382** |
| AR(1) = ARIMA(1,0,0) | 1,225 | 1,517 |
| AR(7) = ARIMA(7,0,0) | 1,226 | 1,519 |
| Seasonal AR with lags 1 and 7 (SARIMA-like) | 1,227 | 1,519 |
| Day-type average (uses my known office schedule) | 1,281 | 1,535 |
| Seasonal naive (same weekday last week) | 2,091 | 2,479 |

- **ADF test:** statistic = −5.96 (5% critical value −2.87), so the series is stationary and needs no differencing (*d* = 0). That is why the ARIMA models above are pure AR models, fitted by least squares.
- **Result:** simple averages are as good as anything. The AR coefficients are small (lag 1: 0.22, lag 7: 0.11), so yesterday tells little about today, and knowing my work schedule does *not* help either.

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
| Hypothesis testing (Mann-Whitney, Kruskal-Wallis, normality, effect sizes, bootstrap CIs, Bonferroni) | sections 1, 4, 5 · `analysis/06_*` |
| Chi-square test of independence | section 4 · `analysis/09_*` |
| Regression (OLS, CIs, cross-validated R²/RMSE/MAE, residuals) | section 2 · `analysis/07_*` |
| Classification (logistic, k-NN, decision tree, random forest, precision/recall/F1, confusion matrix) | section 6 · `analysis/09_*` |
| Clustering (k-means, hierarchical, DBSCAN, elbow, silhouette) | section 6 · `analysis/05_*`, `analysis/10_*` |
| Dimensionality reduction (PCA, t-SNE) | section 6 · `analysis/10_*` |
| Time series (ACF, moving average, Holt-Winters, ADF test, AR / ARIMA(p,0,0), train/test forecast) | section 7 · `analysis/08_*` |

## Limitations
- **Small samples:** 39 office days in total (34 with step data, 35 with both steps and music); about 4 months since the job.
- **Confounders:** the job started together with the semester, autumn and driving more. The regression controls for some of these, but not everything (e.g. weather, mood, sleep).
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
├── analysis/           # 01-10 analysis + figure scripts (common.py / style.py are shared helpers)
└── figures/            # generated charts
```

## How to reproduce

```bash
pip install -r requirements.txt
# run from the repository root
for f in analysis/0*.py analysis/10_*.py; do python "$f"; done
```
