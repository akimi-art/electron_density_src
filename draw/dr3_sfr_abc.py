"""DR3 SFR partitions with shared native-pixel Gaussian draws."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.interpolate import interp1d
from scipy.optimize import curve_fit
from astropy.io import fits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root/'electron_density_src/analysis/SDSS'))
import stacked_sii_ne_vs_mass_sfr_ssfr_sigma_sfr_v1 as old
src=root/'results/legacy_agn_subset/DR3/sfr_grid'
out=src/'abc'
out.mkdir(exist_ok=True)
d=pd.read_csv(src/'members.csv',float_precision='round_trip').query('x>=0.6 and x<1.6').reset_index(drop=True)
assert d.id.nunique()==len(d)==202
x=old.WAVE_GRID
F=[];E=[];native=[]
for a in d.itertuples():
    t=fits.getdata(a.spec_file,'EXTRACT1D')
    w=t['WAVELENGTH'].astype(float)*1e4/(1+a.z)
    f=t['FLUX'].astype(float); e=t['FLUX_ERR'].astype(float)
    bad=(f<np.nanmedian(f)-5*np.nanstd(f))|~np.isfinite(e)|(e<=0)
    f[bad]=e[bad]=np.nan
    f*=1e19;e*=1e19
    native.append((w,f,e))
    F.append(interp1d(w,f,bounds_error=False)(x))
    E.append(interp1d(w,e,bounds_error=False)(x))
F,E=map(np.array,(F,E))
valid=np.isfinite(F)&np.isfinite(E)&(E>0)
def stack(mask):
    ok=valid[mask]
    n=ok.sum(0).astype(float)
    n[n==0]=np.nan
    return np.where(ok,F[mask],0).sum(0)/n,np.sqrt(np.where(ok,E[mask]**2,0).sum(0))/n
def fit(y,e,window=(6650,6800)):
    p=old.fit_sii(y,e,fit_window=window)
    return p[0]/p[1],p
plans={'A':[(6,10),(12,16)],'B':[(6,11),(11,16)],'C':[(6,10),(10,16)]}
if '--split-high' in sys.argv:
    plans={'D':[(6,10),(12,14),(14,16)]}
    out=src/'split_high'
    out.mkdir(exist_ok=True)
bins=list(dict.fromkeys(sum(plans.values(),[])))
m=(x>=6650)&(x<=6800)
rng=np.random.default_rng(42)
noise=np.zeros((len(bins),1000,m.sum()))
for i,(w,f,err) in enumerate(native):
    u=(w>6620)&(w<6830)
    v=interp1d(w[u],rng.normal(size=(1000,u.sum()))*err[u],axis=1,bounds_error=False)(x[m])
    v[:,~valid[i,m]]=0
    assert np.isfinite(v).all()
    for k,(a,b) in enumerate(bins):
        if a/10<=d.x[i]<b/10: noise[k]+=v
rows=[]; draws={}
for k,(a,b) in enumerate(bins):
    keep=(d.x>=a/10)&(d.x<b/10)
    y,e=stack(keep)
    count=valid[keep][:,m].sum(0)
    assert count.min()>0
    r,p=fit(y,e)
    sims=[]
    for v in noise[k]/count:
        t=y.copy();t[m]+=v
        sims.append(fit(t,e)[0])
    draws[a,b]=np.array(sims)
    stats=old.density_summary(r,draws[a,b])
    rows.append(dict(left=a/10,right=b/10,N=keep.sum(),median=d.x[keep].median(),z=d.z[keep].median(),**stats))
    print(rows[-1],flush=True)
    np.savez_compressed(out/f'{a}_{b}.npz',ids=d.id[keep],wave=x,flux=y,error=e,ratio_mc=sims)
tab=pd.DataFrame([dict(plan=key,**rows[bins.index(pair)]) for key,pairs in plans.items() for pair in pairs])
tab.to_csv(out/'summary.csv',index=False)
if '--split-high' in sys.argv:
    print(tab.to_string(index=False))
    sys.exit()
for key,(lo,hi) in plans.items():
    print(key,'Rlow-Rhigh',np.percentile(draws[lo]-draws[hi],[16,50,84]))
plt.rcParams.update({'font.family':'STIXGeneral','mathtext.fontset':'stix','font.size':18,'axes.linewidth':1.5})
fig,axes=plt.subplots(1,3,sharey=True,figsize=(12,4.6),layout='constrained')
for ax,(label,g) in zip(axes,tab.groupby('plan')):
    if label=='A': ax.axvspan(1,1.2,color='.93')
    v=np.log10(g['ne'])
    ax.errorbar(g['median'],v,xerr=[g['median']-g.left,g.right-g['median']],yerr=[v-np.log10(g.ne_lo),np.log10(g.ne_hi)-v],fmt='*',color='#bd193b',ms=16,capsize=5)
    ax.set(xlim=(.55,1.65),ylim=(1.78,2.86),xticks=[.6,.8,1,1.2,1.4,1.6],title=f'{label}     $N={g.N.sum()}$')
    ax.minorticks_on()
    ax.tick_params(which='both',direction='in',top=True,right=True,labelsize=15)
fig.supxlabel(r'$\log(\mathrm{SFR}/[M_\odot\,\mathrm{yr}^{-1}])$')
axes[0].set_ylabel(r'$\log(n_{\rm e}/\mathrm{cm}^{-3})$')
for ext in ['png','pdf']: fig.savefig(out/f'comparison.{ext}',dpi=180)
