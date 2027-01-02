"""Diagnostics for the 1.0-1.2 dex DR3 stack."""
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
out=src/'check11'
out.mkdir(exist_ok=True)
d=pd.read_csv(src/'members.csv',float_precision='round_trip').query('bin_index==11').reset_index(drop=True)
assert d.id.nunique()==len(d)==36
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
y,e=stack(slice(None))
t=fits.getdata(src/'sfr_manual_bin11.fits')
np.testing.assert_allclose(y,t['FLUX']*1e19,atol=1e-12)
np.testing.assert_allclose(e,t['FLUX_ERR']*1e19,atol=1e-12)
R,p=fit(y,e)
print('base',R,p,old.R_MAX)
d['omit_R']=[fit(*stack(d.index!=i))[0] for i in d.index]
d['delta']=d.omit_R-R
d['peak']=np.nanmax(F[:,(x>6710)&(x<6740)],1)
d.to_csv(out/'influence.csv',index=False)
order=d.delta.abs().sort_values(ascending=False).index
print(d.loc[order[:7],['id','z','omit_R','peak']])
m=(x>=6650)&(x<=6800)
print('count',np.unique(valid[:,m].sum(0),return_counts=True))
for win in [(6680,6765),(6700,6750)]:
    print(win,fit(y,e,win)[0])
print('unweighted',fit(y,np.ones_like(e))[0])
def linear(w,a,b,v,s,c,l):
    return old.sii_model(w,a,b,v,s,c)+l*(w-6725)
q=curve_fit(linear,x[m],y[m],sigma=e[m],p0=[*p,0])[0]
print('linear',q[0]/q[1])
res=(y-old.sii_model(x,*p))/e
print('max residual',x[m][np.argmax(abs(res[m]))],max(abs(res[m])))
for i in order[:3]:
    w,f,err=native[i]
    u=(w>6704)&(w<6746)
    print(d.id[i],np.round([w[u],f[u],err[u]],3))
rng=np.random.default_rng(42)
noise=np.zeros((1000,m.sum()))
for w,f,err in native:
    u=(w>6630)&(w<6820)
    noise+=interp1d(w[u],rng.normal(size=(1000,u.sum()))*err[u],axis=1)(x[m])/len(d)
draw=[]
for v in noise:
    yy=y.copy(); yy[m]+=v
    draw.append(fit(yy,e)[0])
print('native mc',np.percentile(draw,[16,50,84]),np.mean(np.array(draw)<old.R_MAX))
np.savetxt(out/'native_mc.csv',draw,header='R',comments='')
print('core residual',np.max(abs(res[(x>6705)&(x<6745)])))
print('single pixel spikes >5 sigma')
for i,(w,f,err) in enumerate(native):
    a=(f[1:-1]-.5*(f[:-2]+f[2:]))/np.sqrt(err[1:-1]**2+.25*(err[:-2]**2+err[2:]**2))
    u=(w[1:-1]>6705)&(w[1:-1]<6745)&(abs(a)>5)
    if u.any():print(d.id[i],w[1:-1][u],a[u])
plt.rcParams.update({'font.family':'STIXGeneral','mathtext.fontset':'stix','font.size':14})
fig=plt.figure(figsize=(11,8),layout='constrained')
gs=fig.add_gridspec(3,2,height_ratios=[2,1,2])
ax=fig.add_subplot(gs[0,:]); b=fig.add_subplot(gs[1,:],sharex=ax)
ax.plot(x,y,color='k',label='36 galaxies')
ax.fill_between(x,y-e,y+e,color='.87')
ax.plot(x,old.sii_model(x,*p),color='#bd193b',label='Doublet fit')
ax.plot(x,stack(d.id!=2707)[0],color='#387291',ls='--',label='Without 2707')
ax.legend(loc='upper left',fontsize=12)
ax.set(ylabel='Flux density',xlim=(6650,6800),ylim=(.025,.30))
ax.tick_params(labelbottom=False)
b.axhline(0,color='.6'); b.plot(x,res,color='k')
b.set(ylabel=r'Residual / $\sigma$',xlabel='Rest wavelength [Å]',ylim=(-4,4))
c=fig.add_subplot(gs[2,0]); h=fig.add_subplot(gs[2,1])
i=order[0];w,f,err=native[i]
u=(w>6680)&(w<6770)
c.errorbar(w[u],f[u],yerr=err[u],fmt='o-',ms=3,color='#387291',lw=1)
c.set(xlabel='Rest wavelength [Å]',ylabel='Flux density',title='ID 2707   ·   Native pixels')
for a in [ax,b,c]:
    for l in old.SII_WAVES:a.axvline(l,color='#bd193b',lw=1,ls=':',alpha=.8)
s=d.sort_values('omit_R').reset_index()
h.scatter(s.omit_R,np.arange(len(s)),s=14,color='#387291')
for i in [0,35]: h.annotate(str(s.id[i]),(s.omit_R[i],i),xytext=(6 if not i else -40,0),textcoords='offset points')
h.axvline(R,color='k',label='Full stack')
h.axvline(old.R_MAX,color='#bd193b',ls='--',label='Low-density limit')
h.set(xlabel='[S II] 6716 / 6731',ylabel='Rank',title='Leave one out',xlim=(1.42,1.91))
h.legend(loc='upper left',fontsize=11)
for a in [ax,b,c,h]:a.tick_params(direction='in',top=True,right=True)
for ext in ['png','pdf']:fig.savefig(out/f'diagnostics.{ext}',dpi=160)
i=d.index[d.id==47870][0]
w,f,err=native[i]
k=np.argmin(abs(w-6714.77))
g=f.copy()
g[k]=(g[k-1]+g[k+1])/2
print('replace peak',fit(y+(interp1d(w,g,bounds_error=False)(x)-F[i])/36,e)[0])
