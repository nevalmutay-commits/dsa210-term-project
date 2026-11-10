"""Apple Health export.xml -> hourly steps / distance / flights (iPhone sources only, Apple Watch excluded to avoid double counting).

Usage: python src/extract_steps.py data/raw/apple_health_export/export.xml data/processed/steps_hourly.csv
"""
import sys, csv, collections
import xml.etree.ElementTree as ET
src_xml, out_csv = sys.argv[1], sys.argv[2]
TYPES = {"HKQuantityTypeIdentifierStepCount":"steps",
         "HKQuantityTypeIdentifierDistanceWalkingRunning":"distance_km",
         "HKQuantityTypeIdentifierFlightsClimbed":"flights"}
agg = collections.defaultdict(lambda: {"steps":0.0,"distance_km":0.0,"flights":0.0})
for ev, el in ET.iterparse(src_xml, events=("end",)):
    if el.tag == "Record":
        t = el.get("type")
        if t in TYPES and "Watch" not in el.get("sourceName",""):
            s = el.get("startDate")          # e.g. "2026-08-12 08:41:00 +0300" (local time)
            key = (s[:10], int(s[11:13]))
            agg[key][TYPES[t]] += float(el.get("value"))
        el.clear()
with open(out_csv, "w", newline="") as f:
    w = csv.writer(f); w.writerow(["date","hour","steps","distance_km","flights"])
    for (d,h),v in sorted(agg.items()):
        w.writerow([d,h,round(v["steps"]),round(v["distance_km"],3),round(v["flights"])])
print(len(agg), "hourly rows written")
