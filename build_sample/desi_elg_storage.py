"""Estimate uncompressed storage for retained ELG spectra, not transfer size."""
from pathlib import Path
import csv
import numpy as np
from astropy.io import fits

root = Path(__file__).resolve().parents[2]
out = root/'results/desi_dr1'
out.mkdir(exist_ok=True,parents=True)
upper = 9824/3729.88 - 1
print('nominal z max',upper)
with (out/'elg_storage.csv').open('w',newline='') as stream:
    writer=csv.writer(stream)
    writer.writerow(['program','selection','spectra','coadd_files','est_TB'])
    for prog in ('dark','bright'):
        path=root/f'data/data_DESI/DESI_DR1/catalog/desi_dr1_subset/dr1_bgs_elg_{prog}.fits.gz'
        with fits.open(path,character_as_bytes=True) as hd:
            t=hd[1].data
            elg=(t['DESI_TARGET'] & 2)!=0
            pix=t['HEALPIX'][elg]
            z=t['Z'][elg]
            gal=t['SPECTYPE'][elg]==b'GALAXY'
            good=gal & (t['ZWARN'][elg]==0) & (t['COADD_FIBERSTATUS'][elg]==0) & (z>0)
            cov=(z>0)&(z<=upper)
            for name,mask in [('all',np.ones(len(z),bool)),('coverage',cov),('0<z<1.6',(z>0)&(z<1.6)),('0.6<=z<1.6',(z>=.6)&(z<1.6)),('0.8<=z<1.2',(z>=.8)&(z<1.2)),('galaxy_coverage',gal&cov),('basic',good),('basic_coverage',good&cov),('basic_0.6_1.6',good&(z>=.6)&(z<1.6)),('basic_0.8_1.2',good&(z>=.8)&(z<1.2))]:
                n=int(mask.sum())
                row=[prog,name,n,np.count_nonzero(np.bincount(pix[mask])),round(n*446700/1e12,5)]
                print(*row,flush=True)
                writer.writerow(row)
