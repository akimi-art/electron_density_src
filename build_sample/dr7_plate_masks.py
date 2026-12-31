"""Python 3.8+. Run one instance per working directory. Keep spectra only with --keep-plates."""
import argparse
from contextlib import contextmanager
import csv
import gzip
import hashlib
from pathlib import Path
import subprocess
import tempfile
import time
from collections import Counter, defaultdict

import numpy as np
import requests
from astropy.io import fits

BITS = sum(1 << i for i in (22, 23, 24, 27, 28))
REST = np.array([6718.29, 6732.67])
FIELDS = 'PLATEID MJD FIBERID z status AND6717 AND6731 OR6717 OR6731 AND OR AND_pixels OR_pixels detail'.split()


class PlateMismatch(ValueError):
    """Requested observation and primary FITS header disagree."""


def extract(file, plate, mjd, targets):
    with fits.open(file, memmap=False) as hd:
        h = hd[0].header
        actual = (int(h['PLATEID']), int(h['MJD']))
        if actual != (plate, mjd):
            raise PlateMismatch(f'Plate/MJD mismatch: requested {plate:04d}-{mjd:05d}, '
                                f'header {actual[0]:04d}-{actual[1]:05d}')
        fibers = hd[5].data['FIBERID']
        index = {int(f): i for i, f in enumerate(fibers)}
        masks = hd[2].data, hd[3].data
        if len(index) != len(fibers) or any(m.shape != (len(fibers), h['NAXIS1']) for m in masks):
            raise ValueError('Invalid fiber map or masks')
        rows = []
        for fiber, z in targets:
            key = [plate, mjd, fiber, z]
            centers = np.rint((np.log10(REST*(1+z))-h['COEFF0'])/h['COEFF1']).astype(int)
            pixels = centers[:, None]+np.arange(-1, 2)
            if fiber not in index or pixels.min() < 0 or pixels.max() >= h['NAXIS1']:
                reason = 'Missing fiber' if fiber not in index else 'Incomplete wavelength coverage'
                rows.append(key+['error']+['']*8+[reason])
                continue
            data = np.array([m[index[fiber], pixels] for m in masks], dtype=np.int64) & BITS
            values = np.bitwise_or.reduce(data, axis=2)
            flags = np.any(values, axis=1).astype(int)
            detail = [';'.join(map(str, plane.ravel())) for plane in data]
            rows.append(key+['ok', *values.ravel(), *flags, *detail, ''])
        return rows


@contextmanager
def temporary_plate():
    # Keep large files off the shared cache. Close before invoking rsync.
    with tempfile.NamedTemporaryFile(prefix='sdss_', suffix='.fits', delete=False) as handle:
        path = Path(handle.name)
    try:
        yield path
    finally:
        path.unlink(missing_ok=True)


def download(session, p, m, targets):
    url = f'https://das.sdss.org/spectro/2d_26/{p:04d}/spPlate-{p:04d}-{m:05d}.fits'
    for delay in (60, 300, 900, 1800, 3600, None):
        wait = delay
        try:
            with temporary_plate() as file:
                with session.get(url, stream=True, timeout=(20, 180)) as r:
                    if r.status_code in (429, 503) and delay:
                        from urllib3.util.retry import Retry
                        wait = max(delay, Retry().get_retry_after(r) or 0)
                    r.raise_for_status()
                    with file.open('wb') as out:
                        for chunk in r.iter_content(1024*1024):
                            out.write(chunk)
                return extract(file, p, m, targets)
        except requests.RequestException as exc:
            if (delay is None or isinstance(exc, requests.exceptions.SSLError) or
                    (exc.response is not None and exc.response.status_code not in (429,502,503,504))):
                raise
            print(f'{exc}. Retrying in {wait}s', flush=True)
            time.sleep(wait)


def via_rsync(p, m, targets, archive=None):
    name = f'spPlate-{p:04d}-{m:05d}.fits'
    url = f'rsync://dtn.sdss.org/dr8/sdss/spectro/redux/26/{p:04d}/{name}'
    saved = archive/name if archive else None
    if saved and saved.is_file():
        return extract(saved, p, m, targets)
    with temporary_plate() as file:
        for wait in (60, 300, 900, None):
            try:
                subprocess.run(['rsync', '--timeout=180', '--partial', url, str(file)],
                               stdout=subprocess.DEVNULL, check=True, timeout=1200)
                rows = extract(file, p, m, targets)
                if saved:
                    import shutil
                    partial = saved.with_suffix('.fits.part')
                    shutil.copyfile(file, partial)
                    partial.replace(saved)
                return rows
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
                if wait is None or getattr(exc, 'returncode', None) in (1, 2, 11, 23):
                    raise
                print(f'{exc}. Retrying in {wait}s', flush=True)
                time.sleep(wait)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--test', action='store_true', help='First plate only')
    parser.add_argument('--rsync', action='store_true', help='Use SDSS DTN, DR8 redux 26')
    parser.add_argument('--all-dr7', action='store_true', help='Use all MPA-JHU DR7 observations')
    parser.add_argument('--keep-plates', type=Path, help='Retain validated spPlate files here (rsync only)')
    args = parser.parse_args()
    if args.keep_plates:
        if not args.rsync:
            parser.error('--keep-plates requires --rsync')
        args.keep_plates.mkdir(parents=True, exist_ok=True)
    src = Path(__file__).with_name('dr7_all_targets.csv.gz' if args.all_dr7 else 'sdss_sii_targets.csv.gz')
    groups = defaultdict(dict)
    with gzip.open(src, 'rt') as stream:
        for row in csv.DictReader(stream):
            p, m, f = (int(row[k]) for k in FIELDS[:3])
            z = float(row['z'])
            if not np.isfinite(z) or z <= (-1 if args.all_dr7 else 0) or f in groups[p,m]:
                raise ValueError((p,m,f,z))
            groups[p,m][f] = z
    tag = hashlib.sha256(src.read_bytes()+str((BITS,REST.tolist(),1)).encode()).hexdigest()[:16]
    cache = Path('plate_masks_'+tag)
    if args.rsync:
        cache = Path(str(cache)+'_dtn26')
    cache.mkdir(exist_ok=True)
    keys = sorted(groups)
    if args.all_dr7 and sum(map(len,groups.values())) != 927552:
        raise ValueError('Unexpected full DR7 target count')
    if args.test:
        keys = keys[:1]
    output = Path(('test_' if args.test else '')+('all_dr7_' if args.all_dr7 else '')+('dtn26_' if args.rsync else '')+'sdss_sii_plate_masks.csv.gz')
    tmp = output.with_suffix('.part')
    counts = Counter()
    print(f'{len(keys):,} plates, {sum(len(groups[k]) for k in keys):,} targets', flush=True)
    with requests.Session() as session, gzip.open(tmp, 'wt', newline='') as out:
        writer = csv.writer(out)
        writer.writerow(FIELDS)
        for i, (p,m) in enumerate(keys, 1):
            part = cache/f'{p:04d}-{m:05d}.csv'
            targets = groups[p,m].items()
            archived = not args.keep_plates or (args.keep_plates/f'spPlate-{p:04d}-{m:05d}.fits').is_file()
            if part.exists() and archived:
                with part.open() as source:
                    rows = list(csv.reader(source))
                if [(int(r[0]),int(r[1]),int(r[2]),float(r[3])) for r in rows] != [(p,m,f,z) for f,z in targets]:
                    raise ValueError(f'Invalid cache: {part}')
            else:
                print(f'{i}/{len(keys)} downloading {part.stem}', flush=True)
                try:
                    rows = (via_rsync(p, m, targets, args.keep_plates) if args.rsync else
                            download(session, p, m, targets))
                except PlateMismatch as exc:
                    message = f'{exc}; {len(targets)} targets excluded'
                    print(message, flush=True)
                    with (cache/'mismatch.log').open('a') as log:
                        print(time.strftime('%Y-%m-%d %H:%M:%S'), message, file=log)
                    rows = [[p,m,f,z,'error']+['']*8+[str(exc)] for f,z in targets]
                except requests.HTTPError as exc:
                    if exc.response.status_code != 404:
                        raise
                    print(exc, flush=True)
                    rows = [[p,m,f,z,'missing']+['']*8+['HTTP 404'] for f,z in targets]
                # A coverage gap is intrinsic to the plate; redownloading cannot fix it.
                if all(r[4]=='ok' or r[-1]=='Incomplete wavelength coverage' for r in rows):
                    with part.with_suffix('.tmp').open('w',newline='') as dst:
                        csv.writer(dst).writerows(rows)
                    part.with_suffix('.tmp').replace(part)
            writer.writerows(rows)
            counts.update(r[4] for r in rows)
            if i % 10 == 0 or i == len(keys):
                print(f'{i}/{len(keys)} {dict(counts)}', flush=True)
    tmp.replace(output)
    print(output, 'COMPLETE' if counts['ok']==sum(counts.values()) else 'PARTIAL: inspect status/detail')


if __name__ == '__main__':
    main()
