"""Paired noise draws, holding other JADES members and the wide He I fit fixed."""
import numpy as np
import pandas as pd
from physical_samples_v3 import root,j
from sii_pixels_v3 import wide_wave as wave,extract_pixels
from sii_fit_v3 import fit,ratio,logn
src=root/'sii_stacks_v3'
out=src/'fixed_mass_z_wide_hei'
members=pd.read_csv(out/'members_2.csv')
z=np.load(out/'stack_2.npz')
assert np.array_equal(z['ids'],members.id.values)
paths={p.name:p for p in (root.parent/'data/data_JADES/JADES_DR4/JADES_DR4_full_spectra').glob('*/*x1d.fits')}
names=pd.read_csv(src/'dr4_inputs.csv').set_index('id').file
obs={row['Unique_ID']:row for row in j}
rng=np.random.default_rng(6731)
n=3000
noise=[]
for key,flux in zip(z['ids'],z['flux']):
    f,T=extract_pixels(paths[names[key]],obs[key],wave)
    np.testing.assert_allclose(f,flux)
    noise.append(rng.normal(size=(n,T.shape[1]))@T.T)
noise=np.array(noise)
rows=[]
for upper in [np.inf,6.7]:
    m=members.z.values<upper
    y=np.nanmean(z['flux'][m],axis=0)
    sim=y+noise[m].sum(0)/np.isfinite(z['flux'][m]).sum(0)
    R=fit(wave,y,helium=True)[0]
    rs=np.array([fit(wave,v,helium=True)[0] for v in sim])
    p16,p84=np.nanpercentile(rs,[16,84])
    den,lo,hi=10**np.interp([R,p84,p16],ratio[::-1],logn[::-1],left=np.nan,right=np.nan)
    rows.append([m.sum(),members.z[m].median(),members.z[m].max(),R,(p84-p16)/2,den,lo,hi,np.log10(hi/lo)/2,np.isfinite(rs).sum()])
df=pd.DataFrame(rows,columns='N z_med z_max R err_R ne ne_lo ne_hi err_dex nfit'.split())
print(df.to_string(index=False))
df.to_csv(out/'z6_check.csv',index=False)
