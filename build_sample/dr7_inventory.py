"""Export MPA-JHU DR7 observation IDs locally or audit filenames on the cluster."""
import argparse
import csv
import gzip
import os
from pathlib import Path
import re
from collections import Counter

FIELDS = ['PLATEID', 'MJD', 'FIBERID']
MANIFEST = Path(__file__).with_name('dr7_ids.csv.gz')
NAME = re.compile(r'(spSpec|spec)-(\d+)-(\d+)-(\d+)\.fits?(?:\.gz|\.bz2)?', re.I)


def export(root):
    from astropy.io import fits
    folder = root / 'results/sdss_sky'
    with gzip.open(folder / 'sdss_sii_targets.csv.gz', 'rt') as stream:
        plot = {tuple(int(row[k]) for k in FIELDS) for row in csv.DictReader(stream)}
    with fits.open(root / 'data/data_SDSS/DR7/fits_files/gal_info_dr7_v5_2.fit') as hdus:
        table = hdus[1].data
        ids = set(zip(*(table[k].tolist() for k in FIELDS)))
        print('Rows', len(table), 'unique', len(ids), 'plot', len(plot), 'outside catalog', len(plot - ids))
    print('Ranges', [(min(c), max(c)) for c in zip(*ids)])
    if plot - ids or any(min(key) <= 0 for key in ids):
        raise ValueError('Review IDs before exporting')
    with gzip.open(folder / MANIFEST.name, 'wt', compresslevel=4) as stream:
        writer = csv.writer(stream)
        writer.writerow(FIELDS + ['in_plot'])
        for key in sorted(ids):
            writer.writerow((*key, int(key in plot)))


def fail(error):
    raise error


def audit(root):
    counts = Counter()
    scanned = 0
    for directory, _, files in os.walk(root, onerror=fail):
        for name in files:
            scanned += 1
            if scanned % 50000 == 0:
                print('Scanned', scanned, flush=True)
            match = NAME.fullmatch(name)
            if match:
                kind, a, b, fiber = match.groups()
                p, m = (b, a) if kind.lower() == 'spspec' else (a, b)
                if os.path.getsize(os.path.join(directory, name)):
                    counts[int(p), int(m), int(fiber)] += 1
    print('Files', scanned, 'distinct spectrum IDs', len(counts), flush=True)
    total = Counter()
    found = Counter()
    duplicates = 0
    output = Path('dr7_missing.csv.gz')
    temp = output.with_suffix('.tmp')
    with gzip.open(MANIFEST, 'rt') as source, gzip.open(temp, 'wt', compresslevel=3) as dest:
        reader = csv.reader(source)
        writer = csv.writer(dest)
        writer.writerow(next(reader) + ['relative_path'])
        for row in reader:
            p, m, f, selected = map(int, row)
            n = counts[p, m, f]
            duplicates += n > 1
            for label in (['DR7', 'Plot'] if selected else ['DR7']):
                total[label] += 1
                found[label] += bool(n)
            if not n:
                writer.writerow(row + [f'{p:04d}/spSpec-{m:05d}-{p:04d}-{f:03d}.fit'])
    temp.replace(output)
    for label in total:
        print(f'{label}: {found[label]:,} / {total[label]:,} found, {total[label]-found[label]:,} missing')
    print('IDs with multiple files:', duplicates, 'Missing list:', output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--export', action='store_true', help='directory is project root')
    args = parser.parse_args()
    if not args.directory.is_dir():
        parser.error('Directory does not exist')
    (export if args.export else audit)(args.directory)
