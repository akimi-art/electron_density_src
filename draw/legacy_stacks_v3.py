"""Replay fixed-mass DR3 reduction on both releases without changing old products."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from astropy.io import fits
from scipy.interpolate import interp1d
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root/'electron_density_src/analysis/SDSS'))
import stacked_sii_ne_vs_mass_sfr_ssfr_sigma_sfr_v1 as old
prior=root/'results/csv/stacked_sii_ne_vs_z_fixed_mass'
out=root/'results/sii_stacks_v3/legacy_fixed_mass'
out.mkdir(exist_ok=True)
members=pd.read_csv(prior/'jades_members.csv',float_precision='round_trip',dtype={'id':str})
ref=pd.read_csv(prior/'density_results.csv')
matched=pd.read_csv(out.parent/'matched_z4/members.csv')
fig,axes=plt.subplots(2,2,figsize=(10,5.5),sharex=True,sharey='row',layout='constrained')
rows=[]
for j,(rel,ext) in enumerate([('DR3','EXTRACT1D'),('DR4','EXTRACT5PIX1D')]):
    old.STACK_DIR=out/rel
    old.STACK_DIR.mkdir(exist_ok=True)
    rng=np.random.default_rng(old.SEED)
    for i,g in members.groupby('bin_index'):
        items=[]
        key=f'z_bin{i}'
        for a in g.itertuples():
            path=a.spec_file
            if j:
                path=path.replace('DR3','DR4').replace('mediumjwst1180','mediumjwst')
                if i==2:
                    assert path in matched.DR4.values
            t=fits.getdata(path,ext)
            w=t['WAVELENGTH'].astype(float)*1e4/(1+a.z)
            f=t['FLUX'].astype(float)
            e=t['FLUX_ERR'].astype(float)
            assert all(np.count_nonzero((w>lo)&(w<hi)&np.isfinite(f))>=n for lo,hi,n in [(6550,6575,2),(6705,6740,2),(6600,6650,3)])
            bad=(f<np.nanmedian(f)-5*np.nanstd(f))|~np.isfinite(e)|(e<=0)
            f[bad]=e[bad]=np.nan
            fi,ei=[interp1d(w,v,bounds_error=False)(old.WAVE_GRID) for v in (f,e)]
            items.append(dict(id=a.id,z=a.z,flux=fi,err=ei,spec_file=path,grating=a.grating,**{key:a.z}))
        results,_=old.stack_highz(items,key,dict(highz_bins=[(g.z.min(),np.nextafter(g.z.max(),np.inf))]),500,rng)
        r=results[0]
        assert r['N']==11 and r['status']=='ok'
        stack=fits.getdata(r['stack_file'])
        if not j:
            saved=fits.getdata(prior/'jades_stacks'/Path(r['stack_file']).name)
            for col in ['FLUX','FLUX_ERR','N_GAL']:
                np.testing.assert_allclose(stack[col],saved[col],rtol=1e-7)
            np.testing.assert_allclose(r['R'],ref.loc[ref.bin_index==i,'R'].item(),rtol=1e-6)
        rows.append(dict(r,release=rel,bin_index=i,bin_hi=g.z.max()))
        ax=axes[i-1,j]
        p=old.fit_sii(stack['FLUX'],stack['FLUX_ERR'])
        x=old.WAVE_GRID
        ax.step(x,stack['FLUX']*1e19,where='mid',color='.25',lw=1)
        ax.plot(x,old.sii_model(x,*p)*1e19,color=['#25628a','#bb4124'][j],lw=2)
        ax.set(xlim=(6650,6800),title=f"{rel}    z ≈ {round(r['z_median'])}    R = {r['R']:.3f}")
df=pd.DataFrame(rows)
df.to_csv(out/'summary.csv',index=False)
print(df[['release','z_median','R','ne','ne_lo','ne_hi']])
fig.supxlabel('Rest wavelength [Å]')
fig.supylabel(r'$f_\lambda$ [$10^{-19}$ erg s$^{-1}$ cm$^{-2}$ Å$^{-1}$]')
fig.savefig(out/'comparison.png',dpi=180)
