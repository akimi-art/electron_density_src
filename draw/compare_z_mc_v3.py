"""Hold stacks and fits fixed while testing noise propagation."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from astropy.io import fits
import matplotlib
matplotlib.use('Agg')
from scipy.interpolate import interp1d
from sii_fit_v3 import fit,ratio,logn
from sii_pixels_v3 import wave,extract_pixels
from physical_samples_v3 import root,j
sys.path.insert(0,str(root.parent/'electron_density_src/analysis/SDSS'))
import stacked_sii_ne_vs_mass_sfr_ssfr_sigma_sfr_v1 as old

rng=np.random.default_rng(8234)
n=1000
src=root/'sii_stacks_v3'
prior=root/'csv/stacked_sii_ne_vs_z_fixed_mass'
members=pd.read_csv(prior/'jades_members.csv',float_precision='round_trip')
oldstats=pd.read_csv(prior/'density_results.csv')
rows=[]
def measure(label,group,method,rs):
    low,mid,high=np.nanpercentile(rs,[16,50,84])
    a,b=np.interp([high,low],ratio[::-1],logn[::-1],left=np.nan,right=np.nan)
    rows.append([label,group,method,mid,(high-low)/2,(b-a)/2])
    print(rows[-1],flush=True)

for i in (1,2):
    data=oldstats[oldstats.bin_index==i].iloc[0]
    stack=fits.getdata(prior/'jades_stacks'/Path(data.stack_file).name)
    model=stack['FLUX'].astype(float)
    err=stack['FLUX_ERR'].astype(float)
    count=stack['N_GAL']
    mask=(old.WAVE_GRID>=6650)&(old.WAVE_GRID<=6800)
    noise=np.zeros((n,len(model)))
    mean=np.zeros(len(model))
    for row in members[members.bin_index==i].itertuples():
        t=fits.getdata(row.spec_file,'EXTRACT1D')
        w=t['WAVELENGTH'].astype(float)*1e4/(1+row.z)
        f=t['FLUX'].astype(float)
        e=t['FLUX_ERR'].astype(float)
        bad=(f<np.nanmedian(f)-5*np.nanstd(f))|~np.isfinite(e)|(e<=0)
        f[bad]=np.nan
        use=(w>6600)&(w<6850)
        w,f,e=w[use],f[use],e[use]
        u=interp1d(w,f,bounds_error=False)(old.WAVE_GRID[mask])
        mean[mask]+=np.nan_to_num(u)
        native=rng.normal(size=(n,len(w)))*e
        native[:,~np.isfinite(f)]=np.nan
        noise[:,mask]+=np.nan_to_num(interp1d(w,native,bounds_error=False)(old.WAVE_GRID[mask]))
    np.testing.assert_allclose(mean[mask]/count[mask],model[mask],rtol=1e-5,atol=1e-29)
    noise[:,mask]/=count[mask]
    assert np.allclose(old.fit_sii(model,err)[0]/old.fit_sii(model,err)[1],data.R)
    rows.append(['DR3',i,'published_run',data.R,(data.R_p84-data.R_p16)/2,(data.log_ne_hi-data.log_ne_lo)/2])
    for method,fl in [('independent_grid',rng.normal(model,err,(n,len(err)))),('native',model+noise)]:
        vals=[]
        for y in fl:
            p=old.fit_sii(y,err)
            vals.append(p[0]/p[1])
        measure('DR3',i,method,vals)

paths={p.name:p for p in (root.parent/'data/data_JADES/JADES_DR4/JADES_DR4_full_spectra').glob('*/*x1d.fits')}
names=pd.read_csv(src/'dr4_inputs.csv').set_index('id').file
obs={row['Unique_ID']:row for row in j}
out=src/'fixed_mass_z_93_97_balanced'
for i in (1,2):
    z=np.load(out/f'stack_{i}.npz')
    noise=np.zeros((n,len(wave)))
    var=np.zeros_like(wave)
    for key in z['ids']:
        f,T=extract_pixels(paths[names[key]],obs[key])
        noise+=rng.normal(size=(n,T.shape[1]))@T.T
        var+=(T*T).sum(axis=1)
    count=np.isfinite(z['flux']).sum(0)
    for method,e in [('independent_grid',rng.normal(size=noise.shape)*np.sqrt(var)),('native',noise)]:
        measure('DR4',i,method,[fit(wave,y)[0] for y in z['mean']+e/count])
pd.DataFrame(rows,columns='sample group method R err_R err_logne'.split()).to_csv(src/'z_error_check.csv',index=False)
