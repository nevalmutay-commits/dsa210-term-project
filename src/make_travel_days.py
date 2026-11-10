"""Travel days = any day with Spotify plays from outside Turkey, plus trips confirmed manually
(days abroad with no Spotify activity). These days are excluded from the daily-routine analyses.

Usage: python src/make_travel_days.py data/processed/spotify_plays.csv data/processed/travel_days.csv
"""
import sys, pandas as pd
src, out = sys.argv[1:3]
MANUAL = {"2026-09-11": "DE", "2026-09-12": "DE", "2026-09-13": "DE"}   # Berlin trip, confirmed by me
s = pd.read_csv(src, parse_dates=["ts_local"])
s = s[s.country.notna() & (s.country != "TR")]
t = s.groupby(s.ts_local.dt.normalize().rename("date")).country.agg(lambda c: c.mode()[0]).reset_index()
t["source"] = "spotify_country"
m = pd.DataFrame({"date": pd.to_datetime(list(MANUAL)), "country": list(MANUAL.values()), "source": "manual"})
t = pd.concat([t, m]).drop_duplicates("date").sort_values("date").reset_index(drop=True)
# fill short gaps inside a trip (two travel days at most 3 days apart -> days in between are travel too)
fill = []
for a, b, c in zip(t.date[:-1], t.date[1:], t.country[:-1]):
    for k in range(1, (b - a).days if (b - a).days <= 3 else 0):
        fill.append({"date": a + pd.Timedelta(days=k), "country": c, "source": "gap_fill"})
t = pd.concat([t, pd.DataFrame(fill)]).sort_values("date")
t.to_csv(out, index=False); print(len(t), "travel days")
