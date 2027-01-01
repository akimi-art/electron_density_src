"""DESI DR1 main dark ELG coadds, 0<Z<1.6. Run from DESI_DR1/catalog."""
import argparse
import hashlib
from pathlib import Path
import shutil
import tempfile
import time
import numpy as np
import requests
from astropy.io import fits

BASE = 'https://desidata.s3.amazonaws.com/dr1/spectro/redux/iron/healpix/main/dark'
IMAGES = {b+'_'+x for b in 'BRZ' for x in ('FLUX','IVAR','RESOLUTION','MASK')}
WAVES = {b+'_WAVELENGTH' for b in 'BRZ'}
TABLES = {'FIBERMAP','EXP_FIBERMAP','SCORES'}


def targets(path):
    with fits.open(path) as h:
        t=h['ZCATALOG'].data
        use=((t['DESI_TARGET'] & 2)!=0) & (t['Z']>0) & (t['Z']<1.6)
        pix=t['HEALPIX'][use]
        order=pix.argsort(kind='stable')
        ids=t['TARGETID'][use][order]
        pp,start=np.unique(pix[order],return_index=True)
        groups=dict(zip(map(int,pp),np.split(ids,start[1:])))
    if len(groups)!=13396 or len(ids)!=5076436:
        raise ValueError('Unexpected DR1 target counts. Check the dark subset.')
    return groups


def validate(file, wanted, deep=False):
    with fits.open(file,memmap=True) as hd:
        if {a.name for a in hd} != IMAGES|WAVES|TABLES|{'PRIMARY'}:
            raise ValueError('Unexpected coadd extensions')
        ids=hd['FIBERMAP'].data['TARGETID']
        if not np.array_equal(np.sort(ids),np.sort(wanted)):
            raise ValueError('TARGETID mismatch')
        if not np.array_equal(hd['SCORES'].data['TARGETID'],ids):
            raise ValueError('SCORES order')
        if not np.array_equal(np.unique(hd['EXP_FIBERMAP'].data['TARGETID']),np.sort(ids)):
            raise ValueError('Exposure IDs')
        for name in IMAGES:
            if hd[name].shape[0]!=len(ids):
                raise ValueError(name)
        if deep:
            for h in hd:
                if h.verify_checksum()!=1 or h.verify_datasum()!=1:
                    raise ValueError('Checksum: '+h.name)


def extract(src, dst, wanted):
    part=dst.with_suffix('.part')
    with fits.open(src,memmap=True) as hd:
        ids=hd['FIBERMAP'].data['TARGETID']
        take=np.isin(ids,wanted)
        if not np.array_equal(np.sort(ids[take]),np.sort(wanted)):
            raise ValueError('Input IDs do not match')
        hd[0].header.add_history('Subset: DR1 iron main dark ELG, 0 < Z < 1.6')
        for h in hd[1:]:
            if h.name in TABLES:
                h.data=h.data[np.isin(h.data['TARGETID'],wanted)]
            elif h.name in IMAGES:
                if h.shape[0]!=len(ids):
                    raise ValueError(h.name)
                h.data=h.data[take]
            elif h.name not in WAVES:
                raise ValueError(h.name)
        hd.writeto(part,overwrite=True,checksum=True)
    validate(part,wanted,True)
    part.replace(dst)


def fetch(session,url,path):
    for delay in (15,60,300,900,None):
        try:
            with session.get(url,stream=True,timeout=(30,180)) as r:
                r.raise_for_status()
                digest=hashlib.md5()
                with path.open('wb') as f:
                    for chunk in r.iter_content(1024*1024):
                        digest.update(chunk)
                        f.write(chunk)
                etag=r.headers.get('ETag','').strip('"')
                if path.stat().st_size!=int(r.headers['Content-Length']) or (len(etag)==32 and digest.hexdigest()!=etag):
                    raise requests.RequestException('Transfer integrity error')
            return
        except requests.RequestException as exc:
            if delay is None or (exc.response is not None and exc.response.status_code in (403,404)):
                raise
            print(exc,'retry in',delay,flush=True)
            time.sleep(delay)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--catalog',type=Path,default=Path('desi_dr1_subset/dr1_bgs_elg_dark.fits.gz'))
    parser.add_argument('--out',type=Path,default=Path('../spectra/dark/elg_z0_1p6'))
    parser.add_argument('--all',action='store_true',help='Process all pixels instead of test pixel 7')
    args=parser.parse_args()
    groups=targets(args.catalog)
    pixels=sorted(groups) if args.all else [7]
    args.out.mkdir(parents=True,exist_ok=True)
    print(args.out.resolve(),len(pixels),'files',sum(len(groups[p]) for p in pixels),'spectra',flush=True)
    done=total=0
    with requests.Session() as session:
        for i,p in enumerate(pixels,1):
            group=args.out/str(p//100)
            group.mkdir(exist_ok=True)
            name=f'coadd-main-dark-{p}.fits'
            dst=group/('elg-'+name)
            wanted=groups[p]
            if dst.exists():
                validate(dst,wanted)
            else:
                if shutil.disk_usage(args.out).free < 5*10**9:
                    raise SystemExit('Less than 5 GB filesystem free. Check quota.')
                print(f'{i}/{len(pixels)} downloading {name}',flush=True)
                with tempfile.TemporaryDirectory() as tmp:
                    src=Path(tmp)/name
                    fetch(session,f'{BASE}/{p//100}/{p}/{name}',src)
                    extract(src,dst,wanted)
            done+=len(wanted)
            total+=dst.stat().st_size
            if i%10==0 or i==len(pixels):
                print(f'{i}/{len(pixels)} {done:,} spectra {total/1e9:.3f} GB',flush=True)
    print('COMPLETE',flush=True)


if __name__=='__main__':
    main()
