"""Exploratory precision checks, no cuts on density or S/N."""
import numpy as np
import pandas as pd
from physical_samples_v3 import root,j
from sii_fit_v3 import fit,ratio,logn
from sii_pixels_v3 import wave,extract_pixels
src=root/'sii_stacks_v3'
out=src/'fixed_mass_z_93_97_z3'
t=pd.concat([pd.read_csv(out/f'members_{i}.csv') for i in (1,2)],ignore_index=True)
paths={p.name:p for p in (root.parent/'data/data_JADES/JADES_DR4/JADES_DR4_full_spectra').glob('*/*x1d.fits')}
names=pd.read_csv(src/'dr4_inputs.csv').set_index('id').file
obs={row['Unique_ID']:row for row in j}
f=[]; noise=[]
rng=np.random.default_rng(6731)
for key in t.id:
    y,T=extract_pixels(paths[names[key]],obs[key])
    f.append(y)
    noise.append(rng.normal(size=(1000,T.shape[1]))@T.T)
f=np.array(f);noise=np.array(noise)
if __name__=='__main__':
    rows=[]
    for cut in (3.,2.5,2.3):
        pairs=[]
        for m in [(t.z<cut).values,(t.z>=cut).values]:
            mean=np.nanmean(f[m],axis=0)
            draws=mean+noise[m].sum(axis=0)/np.isfinite(f[m]).sum(axis=0)
            R=fit(wave,mean)[0]
            rs=np.array([fit(wave,v)[0] for v in draws])
            p16,p84=np.nanpercentile(rs,[16,84])
            loglo,loghi=np.interp([p84,p16],ratio[::-1],logn[::-1],left=np.nan,right=np.nan)
            row=[cut,m.sum(),t.z[m].median(),t.logM[m].median(),(p84-p16)/2,(loghi-loglo)/2]
            print(np.round(row,4),flush=True)
            rows.append(row)
            pairs.append(rs)
        diff=pairs[1]-pairs[0]
        print('R_high minus R_low',np.nanpercentile(diff,[16,50,84]),flush=True)
    pd.DataFrame(rows,columns='split N z_med mass_med R_halfwidth logne_halfwidth'.split()).to_csv(out/'precision_trials.csv',index=False)
