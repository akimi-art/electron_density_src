"""Extract sky quality bits from SDSS spSpec or spec FITS. No network access.
Run: python extract_sdss_sii_masks.py /path/to/spectra
Requires Python 3.8+, numpy and astropy. Input files are read-only.
"""
import argparse
import csv
import gzip
import hashlib
import os
from pathlib import Path
import re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from astropy.io import fits

# DR7: NOSKY, BRIGHTSKY, NODATA, BADSKYCHI, REDMONSTER.
BITS = sum(1 << i for i in (22, 23, 24, 27, 28))
REST = np.array([6718.29, 6732.67])  # vacuum Angstroms
KEY = ['PLATEID','MJD','FIBERID']
FIELDS = KEY + ['z','status','AND6717','AND6731','OR6717','OR6731',
                'AND','OR','AND_pixels','OR_pixels','detail']
PATTERN = re.compile(r'(spSpec|spec)-(\d+)-(\d+)-(\d+)\.fits?(?:\.gz|\.bz2)?$', re.I)


def index_files(folder, targets, limit=None):
    # os.walk materializes the whole directory before yielding any names.
    found = {}
    pending = [folder]
    count = 0
    while pending:
        base = pending.pop()
        with os.scandir(base) as entries:
            for entry in entries:
                count += 1
                if count % 10000 == 0:
                    print(f'Scanned {count:,} entries, matched {len(found):,}', flush=True)
                match = PATTERN.fullmatch(entry.name)
                if not match:
                    if entry.is_dir(follow_symlinks=False):
                        pending.append(entry.path)
                    continue
                kind, a, b, f = match.groups()
                key = (int(b),int(a),int(f)) if kind.lower()=='spspec' else (int(a),int(b),int(f))
                if key in targets:
                    found.setdefault(key, []).append(entry.path)
                    # Smoke tests skip duplicate searches beyond the limit.
                    if limit and len(found)>=limit:
                        return found
    return found


def read_bits(path, key, z):
    with fits.open(path, mode='readonly', memmap=False) as hd:
        h = hd[0].header
        actual = (int(h.get('PLATEID',h.get('PLATE'))),int(h['MJD']),int(h['FIBERID']))
        if actual != key:
            raise ValueError(f'Header ID mismatch {actual}')
        if Path(path).name.lower().startswith('spspec'):
            t = hd[6].data
            centers = np.rint((np.log10(REST*(1+z))-h['COEFF0'])/h['COEFF1']).astype(int)
            masks = t['andMask'],t['orMask']
        else:
            t = hd[1].data
            wave = t['loglam'].astype(float)
            if not np.isfinite(wave).all() or not np.all(np.diff(wave)>0):
                raise ValueError('Invalid loglam')
            centers = np.array([np.argmin(abs(wave-w)) for w in np.log10(REST*(1+z))])
            masks = t['and_mask'],t['or_mask']
        pixels = centers[:,None]+np.arange(-1,2)
        if pixels.min()<0 or pixels.max()>=len(t):
            raise ValueError('Incomplete wavelength coverage')
        # Within each window, reject if ANY pixel has one of the five bits.
        # AND and OR describe how the pipeline combined exposures.
        data = np.array([m[pixels] for m in masks],dtype=np.int64) & BITS
        values = np.bitwise_or.reduce(data,axis=2)
        flags = np.any(values,axis=1).astype(int)
        detail = [';'.join(map(str,plane.ravel())) for plane in data]
        return [*values.ravel(),*flags,*detail]


def extract(job):
    key,z,paths = job
    if len(paths)!=1:
        return [*key,z,'missing' if not paths else 'duplicate',*['']*8,' | '.join(paths)]
    try:
        return [*key,z,'ok',*read_bits(paths[0],key,z),'']
    except Exception as exc:
        return [*key,z,'error',*['']*8,f'{paths[0]}: {exc}']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('spectra',type=Path)
    parser.add_argument('--targets',type=Path,default=Path(__file__).with_name('sdss_sii_targets.csv.gz'))
    parser.add_argument('--out',type=Path,default=Path('sdss_sii_masks.csv.gz'))
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--limit',type=int,help='Test only the first N matching spectra')
    args = parser.parse_args()
    if not args.spectra.is_dir() or args.workers<1 or (args.limit is not None and args.limit<1):
        parser.error('Check spectra directory, worker count and limit')
    if args.limit:
        args.out=args.out.with_name('test_'+args.out.name)
    if args.out.resolve()==args.targets.resolve() or not args.out.name.endswith('.csv.gz'):
        parser.error('Use a separate .csv.gz output')
    print('Reading targets:',args.targets,flush=True)
    targets={}
    with gzip.open(args.targets,'rt') as stream:
        for row in csv.DictReader(stream):
            key=tuple(int(row[k]) for k in KEY)
            z=float(row['z'])
            if key in targets or not np.isfinite(z) or z<=0:
                raise ValueError(f'Invalid target {key}')
            targets[key]=z
    print('Scanning:',args.spectra,'limit:',args.limit,flush=True)
    paths=index_files(args.spectra,targets,args.limit)
    if args.limit:
        print(f'Test: {len(paths)} matches (limit {args.limit})',flush=True)
    else:
        print(f'{len(paths):,} / {len(targets):,} IDs found',flush=True)
    if not paths:
        parser.error('No matching spSpec-MJD-plate-fiber.fit or spec-plate-MJD-fiber.fits files')
    jobs=[(k,targets[k],paths.get(k,[])) for k in (paths if args.limit else targets)]
    # Each complete batch is reusable after interruption. Retry incomplete batches.
    tag=hashlib.sha256(args.targets.read_bytes()+str(args.spectra.resolve()).encode()
                       +Path(__file__).read_bytes()).hexdigest()[:16]
    cache=args.out.parent/('.sii_batches_'+tag)
    cache.mkdir(parents=True,exist_ok=True)
    counts=Counter()
    tmp=args.out.with_name(args.out.name+'.part')
    with ProcessPoolExecutor(max_workers=args.workers) as pool, gzip.open(tmp,'wt',newline='') as stream:
        writer=csv.writer(stream)
        writer.writerow(FIELDS)
        for i in range(0,len(jobs),1000):
            batch=jobs[i:i+1000]
            part=cache/f'{i}.csv'
            if part.exists() and not args.limit:
                with part.open() as src:
                    rows=list(csv.reader(src))
            else:
                rows=list(pool.map(extract,batch,chunksize=20))
                if not args.limit and all(r[4]=='ok' for r in rows):
                    with part.with_suffix('.tmp').open('w',newline='') as dst:
                        csv.writer(dst).writerows(rows)
                    part.with_suffix('.tmp').replace(part)
            assert len(rows)==len(batch)
            writer.writerows(rows)
            counts.update(r[4] for r in rows)
            if i%10000==0 or i+len(batch)==len(jobs):
                print(f'{i+len(batch):,}/{len(jobs):,} {dict(counts)}',flush=True)
    tmp.replace(args.out)
    print(args.out)
    if counts['ok']!=len(jobs):
        print('Partial catalog. Inspect status and detail. Blank flags are unknown, not zero.')


if __name__=='__main__':
    main()
