"""Generate a diagnostic plot from the archived stress report."""
import hashlib
import json
from pathlib import Path
import sys
import matplotlib.pyplot as plt

folder = Path(sys.argv[1])
raw = (folder/'plan.json').read_bytes()
report = json.loads((folder/'report.json').read_text())
if report['plan_sha256'] != hashlib.sha256(raw).hexdigest():
    raise ValueError('Report and plan differ')
fig, ax = plt.subplots(figsize=(8, 3.8), layout='constrained')
for i, (mode, color) in enumerate(zip(json.loads(raw)['modes'], ['#125569','#269573','#cc6125'], strict=True)):
    rows = [r for r in report['rows'] if r['mode'] == mode]
    counts = [sum(r['level'] == k and r['status'] == 'FINISHED' for r in rows) for k in range(6)]
    ax.bar([k+.25*(i-1) for k in range(6)], counts, width=.23, color=color, label=mode)
ax.set_xticks(range(6), ['40 ms','50 ms','60 ms\n1 loss','70 ms\n2 losses','80 ms\n3 losses','60 ms\nshort budget'])
ax.set_ylabel('Completed traces out of 5')
ax.set_title('Delayed integrator stress test • no physical grasp')
ax.legend(frameon=False)
ax.spines[['right','top']].set_visible(False)
fig.savefig(sys.argv[2], dpi=150)
