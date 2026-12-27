"""Shared loading + day labelling used by the later analyses."""
import numpy as np
import pandas as pd

JOB_START, END = "2026-08-12", "2026-12-22"   # music: Spotify extended history

def load():
    steps = pd.read_csv("data/processed/steps_hourly.csv", parse_dates=["date"])
    s = pd.read_csv("data/processed/spotify_plays.csv", parse_dates=["ts_local"], low_memory=False)
    s = s[s.kind == "music"].copy()
    s["date"], s["hour"], s["minutes"] = s.ts_local.dt.normalize(), s.ts_local.dt.hour, s.ms_played / 60000
    work = pd.read_csv("data/processed/work_days.csv", parse_dates=["date", "first_in", "last_out"])
    travel = set(pd.read_csv("data/processed/travel_days.csv", parse_dates=["date"]).date)
    return steps, s, work, travel

def hourly_grid(steps, s, days):
    """Two 24-column matrices (steps, music minutes) with one row per day."""
    st = steps.pivot_table(index="date", columns="hour", values="steps", aggfunc="sum")
    mu = s.pivot_table(index="date", columns="hour", values="minutes", aggfunc="sum")
    st = st.reindex(index=days, columns=range(24)).fillna(0)
    mu = mu.reindex(index=days, columns=range(24)).fillna(0)
    return st, mu

def label_days(days, work_dates):
    """office / evening before office / school weekday / weekend."""
    work_dates = set(work_dates)
    pre = {d - pd.Timedelta(days=1) for d in work_dates}
    def lab(d):
        if d in work_dates: return "Office day"
        if d in pre: return "Evening before office"
        if d.dayofweek < 5: return "School weekday"
        return "Weekend"
    return pd.Series([lab(d) for d in days], index=days)

# ---- added in the December update -------------------------------------------------------
STEPS_END = "2026-12-20"   # last full day of the December Apple Health export
MISSING_STEPS = ("2026-11-21", "2026-12-04")   # no step records at all (recording problem), excluded

def daily_steps(steps, travel, start, end):
    """Daily step totals, without trips abroad, the recording gap and phone-not-carried days."""
    d = steps.groupby("date").steps.sum().reindex(pd.date_range(start, end), fill_value=0)
    gap = (d.index >= MISSING_STEPS[0]) & (d.index <= MISSING_STEPS[1])
    return d[(d > 300) & ~d.index.isin(travel) & ~gap]

def day_type(days, work_dates):
    """Office day / School day (other weekday) / Weekend."""
    work_dates = set(work_dates)
    return pd.Series(["Office day" if d in work_dates else "School day" if d.dayofweek < 5 else "Weekend"
                      for d in days], index=days)

def exam_window(days, path="data/processed/exams.csv", before=2):
    """True on an exam day and on the `before` days leading up to it (study time)."""
    ex = pd.to_datetime(pd.read_csv(path).date)
    win = {e - pd.Timedelta(days=k) for e in ex for k in range(before + 1)}
    return pd.Series([d in win for d in days], index=days)


def daylight_hours(d, lat=41.0):
    """Hours of daylight in Istanbul (latitude 41) for each date, from the standard sunrise equation."""
    decl = np.radians(23.44) * np.sin(2*np.pi*(284 + d.dayofyear)/365)
    return 24/np.pi * np.arccos(-np.tan(np.radians(lat)) * np.tan(decl))
