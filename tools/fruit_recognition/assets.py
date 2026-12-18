"""Small pinned subset of Fruits-360 by Mihai Oltean, CC BY-SA 4.0."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time
from urllib.parse import quote
from urllib.request import urlopen

REVISION = '4a3e02797b3c954df5e694d521017fb6d0191152'
REPO = 'fruits-360/fruits-360-100x100'
WEIGHTS = 'mobilenet_v3_small-047dcff4.pth'
SPLITS = {
    'train': ('Apple Braeburn 1', 'Apple Golden 1', 'Apple Red 1', 'Banana 1', 'Banana 2', 'Banana Lady Finger 1'),
    'calibration': ('Apple Pink Lady 1', 'Banana 3', 'Kiwi 1', 'Orange 1'),
    'test': ('Apple Crimson Snow 1', 'Banana 4', 'Pear Williams 1', 'Pineapple 1'),
}


CONFIRM = dict(SPLITS, test=('Apple Granny Smith 1', 'Banana Red 1', 'Peach 1', 'Strawberry 1'))


GRAPE = {
    'train': ('Apple 5', 'Apple 7', 'Apple 9', 'Grape White 1', 'Grape Blue 1', 'Grape Pink 1'),
    'calibration': ('Apple 11', 'Grape White 2', 'Kiwi 1', 'Orange 1'),
    'test': ('Apple 13', 'Grape White 3', 'Cucumber 1', 'Tomato 1'),
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch(url, path, blob=None):
    if not path.exists():
        for attempt in range(4):
            try:
                with urlopen(url, timeout=30) as response:
                    data = response.read()
                break
            except OSError:
                if attempt == 3:
                    raise
                time.sleep(2**attempt)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    if blob:
        data = path.read_bytes()
        if hashlib.sha1(f'blob {len(data)}\0'.encode() + data).hexdigest() != blob:
            raise ValueError(f'Git blob mismatch {path}')
    return path


def prepare(root, confirm=False, grape=False):
    root.mkdir(exist_ok=True, parents=True)
    model = fetch('https://download.pytorch.org/models/'+WEIGHTS, root/WEIGHTS)
    if not sha(model).startswith('047dcff4'):
        raise ValueError('Backbone hash mismatch')
    rows = []
    for split, groups in (GRAPE if grape else CONFIRM if confirm else SPLITS).items():
        for group in groups:
            url = f'https://api.github.com/repos/{REPO}/contents/Training/{quote(group)}?ref={REVISION}'
            index = fetch(url, root/'indexes'/(group+'.json'))
            files = sorted((f for f in json.loads(index.read_text()) if f['name'].endswith('.jpg')),
                           key=lambda f: f['name'])
            if len(files) < 16:
                raise ValueError(group)
            for i in range(16):
                f = files[i*len(files)//16]
                rows.append(dict(group=group, split=split, path=f['path'], blob=f['sha'],
                                 scene=f'{split}/{group}/{i//2}'))
    def download(row):
        path = fetch(f"https://raw.githubusercontent.com/{REPO}/{REVISION}/"+quote(row['path']),
                     root/row['path'], row['blob'])
        row['sha256'] = sha(path)
    with ThreadPoolExecutor(max_workers=5) as pool:
        list(pool.map(download, rows))
    manifest = dict(confirm=confirm, grape=grape, revision=REVISION, backbone_sha256=sha(model), rows=rows,
                    attribution='Mihai Oltean, Fruits-360, CC BY-SA 4.0',
                    source=f'https://github.com/{REPO}/tree/{REVISION}')
    with (root/'manifest.json').open('x') as out:
        json.dump(manifest, out, indent=2)
    print(len(rows), 'verified images')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--grape', action='store_true')
    group.add_argument('--confirm', action='store_true')
    args = parser.parse_args()
    prepare(args.root, args.confirm, args.grape)
