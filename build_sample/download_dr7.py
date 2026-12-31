"""Download DR7 spSpec files by plate. Run one instance per destination."""
import argparse
import csv
import gzip
from pathlib import Path
import time
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from astropy.io import fits


def fetch(path, key, session):
    url = f'https://das.sdss.org/spectro/1d_26/{key[0]:04d}/1d/{path.name}'
    tmp = path.with_suffix('.part')
    try:
        with session.get(url, stream=True, timeout=(10, 60)) as response, tmp.open('wb') as out:
            response.raise_for_status()
            for chunk in response.iter_content(65536):
                out.write(chunk)
        with fits.open(tmp) as hd:
            h = hd[0].header
            actual = tuple(int(h[k]) for k in ('PLATEID', 'MJD', 'FIBERID'))
            if actual != key or not {'andmask', 'ormask'} <= {n.lower() for n in hd[6].columns.names}:
                raise ValueError('Unexpected spectrum or mask')
            info = hd[-1].fileinfo()
            if tmp.stat().st_size < info['datLoc'] + info['datSpan']:
                raise ValueError('Truncated FITS')
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def fetch_with_pause(path, key, session):
    # The adapter already handles short interruptions and Retry-After.
    delays = iter((5, 15, 30, 60))
    while True:
        try:
            return fetch(path, key, session)
        except requests.HTTPError as exc:
            if exc.response.status_code not in (502, 503, 504):
                raise
            minutes = next(delays, None)
            if minutes is None:
                raise
            print(f'{time.strftime("%F %T")} {path.name} HTTP {exc.response.status_code}: '
                  f'retrying same file in {minutes} min', flush=True)
            time.sleep(minutes * 60)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination', type=Path)
    parser.add_argument('--limit', type=int, help='Number of new files to try')
    args = parser.parse_args()
    root = args.destination.resolve(strict=True)
    manifest = Path(__file__).with_name('dr7_ids.csv.gz')
    ok = skipped = failed = consecutive = 0
    with requests.Session() as session, gzip.open(manifest, 'rt') as stream, (root / 'download_errors.log').open('a') as log:
        retry = Retry(total=3, backoff_factor=2, status_forcelist=(502, 503, 504), raise_on_status=False)
        session.mount("https://", HTTPAdapter(max_retries=retry))
        rows = csv.reader(stream)
        next(rows)
        for i, row in enumerate(rows, 1):
            p, m, f = key = tuple(map(int, row[:3]))
            name = f'spSpec-{m:05d}-{p:04d}-{f:03d}.fit'
            path = root / f'{p:04d}' / name
            if any(item.is_file() and item.stat().st_size for item in (path, root / name)):
                skipped += 1
            else:
                path.parent.mkdir(exist_ok=True)
                try:
                    fetch_with_pause(path, key, session)
                except Exception as exc:
                    if getattr(exc, 'errno', None) in (13, 28, 122):
                        raise
                    failed += 1
                    consecutive += 1
                    print(name, exc, file=log, flush=True)
                    print(name, exc, flush=True)
                    if consecutive >= 5 or getattr(getattr(exc, 'response', None), 'status_code', None) in (429, 502, 503, 504):
                        raise SystemExit('Stopped. Check download_errors.log before resuming.')
                    time.sleep(3)
                else:
                    ok += 1
                    consecutive = 0
            if i % 100 == 0 or i <= 5:
                print(f'{i:,}/927,552 downloaded={ok:,} skipped={skipped:,} failed={failed:,}', flush=True)
            if args.limit and ok + failed >= args.limit:
                break
    print(f'Downloaded={ok:,} skipped={skipped:,} failed={failed:,}')


if __name__ == '__main__':
    main()
