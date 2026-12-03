"""Cloud.ru storage gate shared by preflight and training workers."""
from pathlib import Path
import json
import os
import time
from connectivity_guard import _probe

ROOT = Path('/home/jovyan/dimativator/secant30m_20261203')
DATA = Path('/workspace-SR006.nfs3/dimativator/spectral-wd-matched-tokenized')
HOME = '/home/jovyan'
NFS2 = '/workspace-SR006.nfs2'
NFS3 = '/workspace-SR006.nfs3'
PATHS = [('/', ''), ('/tmp', ''), (HOME, HOME), (str(ROOT), HOME),
         (HOME+'/mlsub-logs', ''), (NFS2, NFS2), (HOME+'/shares/SR006.nfs2/mlsub-logs', NFS2),
         (NFS3, NFS3), (str(DATA), NFS3)]

def guard(pending=0):
    for path, mount in PATHS:
        row = _probe(path, mount)
        free = row.get('available_bytes')
        print('disk', json.dumps(row), flush=True)
        if free is None or free <= 5_000_000_000 + pending:
            if ROOT.is_dir():
                (ROOT/'STOP').touch()
            if free is not None and free < 5_000_000_000:
                print('DISK SHORTAGE', row, flush=True)
                if ROOT.resolve() == ROOT:
                    for f in (ROOT/'adamw.pt', ROOT/'adamw.part'):
                        if f.is_file() and not f.is_symlink() and f.stat().st_nlink == 1 and f.stat().st_dev == os.stat(row['measured_path']).st_dev:
                            f.unlink()
                            after = _probe(path, mount)
                            print('emergency_cleanup', f, after, flush=True)
                            if (after.get('available_bytes') or 0) > 5_000_000_000:
                                break
            os._exit(74)
    if (ROOT/'STOP').exists():
        os._exit(74)

def watch():
    while True:
        time.sleep(20)
        guard(1_000_000)

if __name__ == '__main__':
    guard(140_000_000)
    for name in ('train.bin','val.bin'):
        with (DATA/name).open('rb') as f:
            assert len(f.read(2)) == 2
    print('SECANT_PREFLIGHT_OK', flush=True)
