"""Fixed-membership Gaussian MC, independent input pixels and lines."""
import numpy as np
import pandas as pd
from physical_samples_v3 import root,s,j,local,high,fits
from sii_pixels_v3 import wave,extract_pixels
from sii_fit_v3 import fit,ratio,logn

out=root/'sii_stacks_v3'
d=pd.read_csv(out/'manual_bins.csv')
keep=np.isin(s['ROW_ID'],fits.getdata(out/'dr7_stack_input.fits')['ROW_ID'])
paths={p.name:p for p in (root.parent/'data/data_JADES/JADES_DR4/JADES_DR4_full_spectra').glob('*/*x1d.fits')}
names=pd.read_csv(out/'dr4_inputs.csv').set_index('id').file
spectra=[]
cov=[]
for row in j:
    f,T=extract_pixels(paths[names[row['Unique_ID']]],row)
    spectra.append(f)
    cov.append(T@T.T)
spectra,cov=map(np.array,(spectra,cov))
rng=np.random.default_rng(6731)
n=1000
for i,t in d.iterrows():
    k=['mass','sfr','ssfr','sigma','OH'].index(t.parameter)
    loc=t['sample']=='local'
    x=(local if loc else high)[k]
    m=(x>=t.left)&(x<t.right)
    if loc:
        m &= keep
        # Sums of independent Gaussian variables are Gaussian.
        u,v=[s['SII_'+line+'_FLUX'][m].astype(float) for line in ('6717','6731')]
        a,b=[np.linalg.norm(s['SII_'+line+'_FLUX_ERR'][m].astype(float)) for line in ('6717','6731')]
        val=u.sum()/v.sum()
        draws=rng.normal(u.sum(),a,n)/rng.normal(v.sum(),b,n)
    else:
        y=np.nanmean(spectra[m],axis=0)
        count=np.isfinite(spectra[m]).sum(0)
        assert count.min()>0
        # Propagate native noise through overlap integration and the mean.
        C=cov[m].sum(0)/np.outer(count,count)
        vals,V=np.linalg.eigh(C)
        assert vals.min()>-1e-10*vals.max()
        simulated=y+(rng.normal(size=(n,len(y)))*np.sqrt(vals.clip(min=0)))@V.T
        val=fit(wave,y)[0]
        draws=np.array([fit(wave,f)[0] for f in simulated])
    assert m.sum()==t.N and np.isclose(val,t.R)
    lo,hi=np.nanpercentile(draws,[16,84])
    lower,upper=10**np.interp([hi,lo],ratio[::-1],logn[::-1],left=np.nan,right=np.nan)
    d.loc[i,['R16','R84','ne_lo','ne_hi','nfit','n_mc','n_in_grid']]=[lo,hi,lower,upper,np.isfinite(draws).sum(),n,((draws>=ratio[-1])&(draws<=ratio[0])).sum()]
    d.loc[i,'bootstrap_dex']=np.log10(t.ne_hi/t.ne_lo)/2
    d.loc[i,'mc_dex']=np.log10(upper/lower)/2
    if not loc: print(t.parameter,t.N,lower,t['ne'],upper,flush=True)
d['status']=np.where(d[['ne','ne_lo','ne_hi']].notna().all(axis=1),'ok','unconstrained')
d.to_csv(out/'manual_bins_mc.csv',index=False)
print(d.groupby('sample')[['mc_dex','bootstrap_dex','nfit','n_in_grid']].agg(['median','min']))
