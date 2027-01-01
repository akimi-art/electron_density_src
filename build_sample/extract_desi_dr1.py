"""Run in DESI DR1 catalog directory with Python 3.8+, numpy and astropy."""
import argparse
import gzip
import hashlib
from pathlib import Path
import numpy as np
from astropy.io import fits

FIELDS = dict(TARGETID='K', TARGET_RA='D', TARGET_DEC='D', HEALPIX='J',
              Z='D', ZERR='D', ZWARN='K', DELTACHI2='D', SPECTYPE='6A',
              COADD_FIBERSTATUS='J', DESI_TARGET='K', BGS_TARGET='K',
              ZCAT_PRIMARY='L')
BGS, ELG = 1 << 60, 1 << 1
SIZE = 100000


def write_table(src, program, dst):
    # Stream complete FITS rows through gzip without materializing the full table.
    with fits.open(src, memmap=True, character_as_bytes=True) as hd:
        tab = hd['ZCATALOG']
        for name, fmt in FIELDS.items():
            if str(tab.columns[name].format) != fmt:
                raise ValueError(f'{name}: {tab.columns[name].format} vs {fmt}')
        data = tab.data
        def chunks():
            for start in range(0, len(data), SIZE):
                rows = data[start:start+SIZE]
                flags = rows['DESI_TARGET']
                yield rows, (flags & BGS)!=0, (flags & ELG)!=0
        nb = ne = both = 0
        for rows, b, e in chunks():
            nb += int(b.sum())
            ne += int(e.sum())
            both += int((b & e).sum())
        n = nb + ne - both
        print(f'{program}: input={len(data):,} BGS_ANY={nb:,} ELG={ne:,} both={both:,} output={n:,}', flush=True)
        if not n:
            raise ValueError('No targets selected')
        cols = [fits.Column(name=k,format=v,unit=tab.columns[k].unit) for k,v in FIELDS.items()]
        cols.append(fits.Column(name='PROGRAM',format='6A'))
        header = fits.BinTableHDU.from_columns(cols, name='ZCATALOG').header
        header['NAXIS2'] = n
        header['SURVEY'] = 'main'
        header['PROGRAM'] = program
        header['SOURCE'] = src.name
        header['NBGS'] = nb
        header['NELG'] = ne
        header['NBOTH'] = both
        header.add_history('DESI_TARGET bit 60 OR bit 1. No quality or primary cuts.')
        tmp = dst.with_suffix('.part')
        with gzip.open(tmp,'wb',compresslevel=3) as out:
            fits.PrimaryHDU().writeto(out)
            out.write(header.tostring().encode('ascii'))
            written = 0
            for rows,b,e in chunks():
                mask = b | e
                if not mask.any():
                    continue
                # Use astropy to encode logical columns and FITS endianness.
                batch = fits.BinTableHDU.from_columns(cols,nrows=int(mask.sum()))
                for name in FIELDS:
                    batch.data[name][:] = rows[name][mask]
                batch.data['PROGRAM'][:] = program
                import io
                buf = io.BytesIO()
                batch.writeto(buf)
                buf.seek(0)
                fits.Header.fromfile(buf)
                h = fits.Header.fromfile(buf)
                length = h['NAXIS1'] * h['NAXIS2']
                out.write(buf.read(length))
                written += h['NAXIS2']
                if written//1000000 != (written-h['NAXIS2'])//1000000:
                    print(f'{program}: {written:,}/{n:,}',flush=True)
            assert written == n
            out.write(bytes((-n*header['NAXIS1'])%2880))
        tmp.replace(dst)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,default=Path('.'))
    parser.add_argument('--out',type=Path,default=Path('desi_dr1_subset'))
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    sums=[]
    for prog in ('bright','dark'):
        path=args.out/f'dr1_bgs_elg_{prog}.fits.gz'
        write_table(args.input/f'zpix-main-{prog}.fits',prog,path)
        sha=hashlib.sha256()
        with path.open('rb') as f:
            for chunk in iter(lambda:f.read(2**20),b''):
                sha.update(chunk)
        sums.append(f'{sha.hexdigest()}  {path.name}\n')
        print(path, path.stat().st_size, 'bytes',flush=True)
    (args.out/'SHA256SUMS').write_text(''.join(sums))
    print('COMPLETE',flush=True)


if __name__=='__main__':
    main()
