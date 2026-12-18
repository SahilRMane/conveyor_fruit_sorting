"""Fetch pinned scans and small, non-executable subsets of a public zip."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import zipfile
import zlib

HERE = Path(__file__).resolve().parent
URL = 'https://www.kaggle.com/api/v1/datasets/download/leftin/fruit-ripeness-unripe-ripe-and-rotten?datasetVersionNumber=2'
OFFSET = 3895241188
SIZE = 3902096616
FRUITS = ('apple', 'banana', 'orange')
STATES = ('raw', 'ripe', 'rotten')


def digest(data):
    return hashlib.sha256(data).hexdigest()


def get(path, url, expected=None, span=None):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        args = ['curl','-fsSL','--retry','3','--max-time','180']
        if span:
            start, end = span
            args.extend(['--range', f'{start}-{end-1}', '--max-filesize', str(end-start)])
        data = subprocess.check_output(args+[url])
        if span and len(data) != end-start:
            raise ValueError('Incorrect range length')
        if expected and digest(data) != expected:
            raise ValueError(f'Source changed: {path}')
        path.write_bytes(data)
    data = path.read_bytes()
    if expected and digest(data) != expected:
        raise ValueError(f'Corrupt download: {path}')
    return data


def prepare(root):
    for name, (url, sha) in json.loads((HERE/'scans.json').read_text()).items():
        get(root/name, url, sha)
    idx = root/'index.zip'
    get(idx, URL, '3b8c9efc33cf6467f049a01df3447f55633706b736dbf9d90296138b09506b15',
        (OFFSET, SIZE))
    with zipfile.ZipFile(idx) as archive:
        entries = archive.infolist()
    rows = []
    for split, count in [('train', 64), ('test', 20)]:
        for fruit in FRUITS:
            name = fruit if fruit == 'banana' else fruit+'s'
            for state, group in zip(STATES, ('unripe '+fruit, 'fresh'+name, 'rotten'+name)):
                prefix = f'fruit_ripeness_dataset/archive (1)/dataset/dataset/{split}/{group}/'
                items = [e for e in entries if e.filename.startswith(prefix)][:count+1]
                if len(items) != count+1:
                    raise ValueError(prefix)
                first = items[0].header_offset
                chunk = get(root/'blocks'/f'{split}-{fruit}-{state}', URL,
                            span=(OFFSET+first, OFFSET+items[-1].header_offset))
                for i, entry in enumerate(items[:-1]):
                    offset = entry.header_offset-first
                    if chunk[offset:offset+4] != b'PK\x03\x04' or entry.file_size > 8000000:
                        raise ValueError(entry.filename)
                    pos = offset+30+sum(struct.unpack_from('<HH',chunk,offset+26))
                    data = chunk[pos:pos+entry.compress_size]
                    if entry.compress_type == zipfile.ZIP_DEFLATED:
                        data = zlib.decompress(data,-15)
                    if len(data)!=entry.file_size or zlib.crc32(data)!=entry.CRC:
                        raise ValueError('Image integrity check failed')
                    path = Path('photos')/split/fruit/state/(str(i)+Path(entry.filename).suffix)
                    (root/path).parent.mkdir(parents=True,exist_ok=True)
                    (root/path).write_bytes(data)
                    rows.append(dict(split=split,fruit=fruit,state=state,source=entry.filename,
                                     path=str(path),sha256=digest(data)))
                print(split,fruit,state,count,flush=True)
    (root/'photos.json').write_text(json.dumps(rows,indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    prepare(parser.parse_args().folder)
