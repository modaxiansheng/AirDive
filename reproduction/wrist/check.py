"""Reproduce camera separation peaks in mm. Python 3.9+."""
from pathlib import Path
import json,csv,hashlib,math
P=Path(__file__).resolve().parent
def read(name,digest):
    raw=(P/name).read_bytes().replace(b"\r\n",b"\n")
    if hashlib.sha256(raw).hexdigest()!=digest:raise ValueError("changed file: "+name)
    return list(csv.DictReader(raw.decode("ascii").splitlines()))
samples=read("positions.csv","2bcfebc6a8d7490f1c16c9f9e1bcfda0fa26725572fa217457a7d49c63bd9a56")
outcomes=read("outcomes.csv","4a89c7160aaaf8be45b890f05ddd44f0c84ce555bde2c8ccb33cb4d248c19d1d")
for r in outcomes:
    data=[v for v in samples if v["input"]==r["input"]]
    if [int(v["step"])for v in data]!=list(range(int(r["steps"])+1)):raise ValueError("step mismatch")
    for arm in ["left","right"]:
        v=[float(x[arm+"_mm"])for x in data]
        if not all(math.isfinite(x) and x>=0 for x in v):raise ValueError("invalid separation")
        r[arm+"_peak_mm"]=round(max(v),1)
print(json.dumps(outcomes,indent=2))
