"""Work turnstile PDF (raw, not committed) -> daily work-day summary table.

Usage: python src/parse_attendance.py data/raw/attendance.pdf data/processed/work_days.csv
Only date, first entry, last exit, number of turnstile passes and hours at work are kept;
building / gate names are dropped for privacy.
"""
import sys, re, subprocess, pandas as pd
pdf, out_days = sys.argv[1:3]
txt = subprocess.run(["pdftotext", "-layout", pdf, "-"], capture_output=True, text=True).stdout
rows = [m.groups() for line in txt.splitlines()
        if (m := re.match(r"\s*(\d\d\.\d\d\.\d{4})\s+(\d\d:\d\d:\d\d)\s+(Clock-in|Clock-out|Interim entry)", line))]
ev = pd.DataFrame(rows, columns=["date", "time", "event"])
ev["datetime"] = pd.to_datetime(ev.date + " " + ev.time, format="%d.%m.%Y %H:%M:%S")
g = ev.groupby(ev.datetime.dt.date.rename("date"))
days = pd.DataFrame({"first_in": g.datetime.min(), "last_out": g.datetime.max(), "n_passes": g.size()})
days["hours_at_work"] = ((days.last_out - days.first_in).dt.total_seconds() / 3600).round(2)
days.to_csv(out_days)
print(len(days), "work days written")
