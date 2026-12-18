"""Generate pose offsets with the checked local MuJoCo model before live probes."""
import json
import math
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET


def calibrate(suite, binary, output, sha):
    scene = Path(suite['cases']['left']['scene'])
    panda, = [scene.parent / e.get('file') for e in ET.parse(scene).findall('include')
              if Path(e.get('file')).name == 'panda.xml']
    proc = subprocess.run([str(binary), str(scene), suite['poses']], check=True,
                          capture_output=True, text=True, timeout=30)
    offsets = {}
    for line in proc.stdout.splitlines():
        name, *values = line.split()
        row = list(map(float, values))
        if name in offsets or len(row) != 7 or not all(math.isfinite(x) and abs(x) <= .02 for x in row):
            raise ValueError('Invalid native pose offsets')
        offsets[name] = row
    if set(offsets) != {'assess', 'inspect_left', 'inspect_right'}:
        raise ValueError('Incomplete native pose calibration')
    data = dict(poses_sha256=sha(suite['poses']), panda_sha256=sha(panda),
                binary_sha256=sha(binary), offsets=offsets)
    with output.open('x') as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
    suite.update(pose_bias=str(output), pose_bias_sha256=sha(output))
