"""Spotify Extended Streaming History (raw JSON, not committed) -> cleaned plays table.

Usage: python src/parse_spotify.py data/raw/spotify data/processed/spotify_plays.csv
Timestamps are converted from UTC to Istanbul time. IP addresses are dropped for privacy.
"""
import sys, glob, json, pandas as pd
src, out = sys.argv[1:3]
rows = []
for f in sorted(glob.glob(f"{src}/*Streaming_History_*.json")):
    rows += json.load(open(f, encoding="utf-8"))
df = pd.DataFrame(rows).drop_duplicates(subset=["ts", "spotify_track_uri", "spotify_episode_uri", "ms_played"])
df["ts_local"] = pd.to_datetime(df.ts, utc=True).dt.tz_convert("Europe/Istanbul").dt.tz_localize(None)
df["kind"] = (df.spotify_track_uri.notna().map({True: "music", False: "podcast"})
                .where(df.spotify_track_uri.notna() | df.spotify_episode_uri.notna(), "other"))
keep = {"ts_local": "ts_local", "ms_played": "ms_played", "kind": "kind",
        "master_metadata_track_name": "track", "master_metadata_album_artist_name": "artist",
        "episode_show_name": "show", "platform": "platform", "conn_country": "country",
        "shuffle": "shuffle", "skipped": "skipped", "reason_start": "reason_start", "reason_end": "reason_end"}
df = df[list(keep)].rename(columns=keep).sort_values("ts_local")
df.to_csv(out, index=False)
print(len(df), "plays,", df.ts_local.min(), "->", df.ts_local.max())
print(df.groupby("kind").ms_played.sum().div(3.6e6).round(1), "hours")
