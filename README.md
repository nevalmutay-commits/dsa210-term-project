# How did starting a job change my daily life? 🚶‍♀️✈️🎧

**DSA 210 – Term Project · Neval Mutay**

On **12 August 2026** I started working at Turkish Airlines (THY). Two days a week I commute to the office in Florya.
This project uses my **own** data to measure how this change affected my everyday habits: how much I walk, when I move during the day, and (coming next) what and when I listen to music and watch series.

> **Status:** work in progress – steps, work-day and Spotify analysis done; Disney+ analysis coming next.

---

## Key findings so far

| | Before job (1 year) | Since job start |
|---|---|---|
| Median daily steps | **4,790** | **4,155** (−13%) |
| Median daily music listening (weekdays) | **7 min** | **44 min** on other weekdays, **117 min** on office days |

- **I walk less since starting the job.** The drop is statistically significant (Mann-Whitney U, *p* = 0.002).
- **Office days have a completely different rhythm.** Steps peak at 07:00 (commute), 12:00 (lunch) and 16:00 (leaving work), and I barely move in between.
- On office days I walk ~4,130 steps vs ~4,750 on other weekdays. This difference is **not yet significant** (*p* = 0.20, only 26 office days), so more data is needed.
- **The commute turned me into a music listener.** Since starting the job I listen to much more music (*p* < 0.001). On office days I listen ~3× more than on other weekdays (*p* < 0.001), and **57%** of it happens during commute hours (07:00 and 16:00–18:00).

![Steps before vs after](figures/01_steps_before_after.png)

![Hourly profile](figures/02_hourly_office_vs_other.png)

![Music and commute](figures/03_music_commute.png)

**Trips abroad are excluded** from all comparisons, because they don't reflect my daily routine. They are detected from the country Spotify records for each play (e.g. a Berlin trip in Sep 2026 shows up as 17,000-step days with no music at all), see `data/processed/travel_days.csv`.

---

## Data sources (all personal)

| Source | What it contains | How I got it |
|---|---|---|
| **Apple Health** | Step count, walking distance, flights climbed (iPhone, 2017–2026) | Health app → Profile → *Export All Health Data* |
| **THY turnstile records** | Office entry/exit times for every day I went to work | Exported from the company attendance system |
| **Spotify** | Full streaming history 2019–2026 (85k plays) with timestamps | spotify.com → Account privacy → *Extended streaming history* |
| **Disney+** *(coming)* | Viewing history | Personal data request |

**Privacy:** raw exports are **not** included in this repository (see `.gitignore`). Only the processed tables needed to reproduce the analysis are shared. Building and gate names are removed from the work records, IP addresses are removed from the Spotify data, and health data other than activity (steps/distance) is not used.

## Hypotheses

1. **H1:** Daily step count changed after starting the job. → *Supported (p = 0.002)*
2. **H2:** On office days I walk a different amount than on other weekdays. → *Not yet significant*
3. **H3:** On office days I listen to more music, mainly during the commute. → *Supported (p < 0.001)*
4. **H4:** I watch fewer series after starting the job, especially on office days. → *Disney+ data pending*

## Repository structure

```
├── data/
│   ├── raw/            # original exports (NOT committed)
│   └── processed/      # cleaned tables used in the analysis
│       ├── steps_hourly.csv
│       ├── work_days.csv
│       ├── spotify_plays.csv
│       └── travel_days.csv
├── src/                # scripts that turn raw exports into processed tables
├── analysis/           # analysis + figure scripts
└── figures/            # generated charts
```

## How to reproduce

```bash
pip install -r requirements.txt
python analysis/01_steps_before_after.py
python analysis/02_workdays_vs_offdays.py
python analysis/03_music_commute.py
```
