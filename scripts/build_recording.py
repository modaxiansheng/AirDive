"""Export the observed gripper openings in the sorting diagnostic for static hosting."""
from pathlib import Path
import csv, json
root = Path(__file__).resolve().parents[1]
with (root/'reproduction/AirDive-reproduction/aperture.csv').open() as fp:
    rows = list(csv.DictReader(fp))
assert [int(row['step']) for row in rows] == list(range(974))
data = [[float(row[n]) if row[n] else None for n in ['original_measured','original_target','revised_measured','revised_target']] for row in rows]
assert next(i for i,r in enumerate(data) if r[1]!=r[3]) == 47
assert sum(r[2] is not None for r in data)==653
(root/'docs/gripper-data.js').write_text('window.gripperRecord = '+json.dumps(data,separators=(',',':'))+';\n')
