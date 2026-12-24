"""SDSS DR7 [S II] error diagnostics, no S/N selection."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from astropy.io import fits
from astropy.cosmology import Planck18
from scipy.optimize import brentq

root=Path(__file__).resolve().parents[2]/'results'
out=root/'figure'
out.mkdir(exist_ok=True)
def factor(z):
    return 4*np.pi*Planck18.luminosity_distance(z).to_value('cm')**2

zmax=brentq(lambda z:factor(z)*1e-17-1e39,.001,.4)
with fits.open(root/'fits/mpajhu_dr7_v5_2_master_v2_Ka03_Reu.fits') as hd:
    t=hd[1].data
    z=t['Z'].astype(float)
    ok=(z>0)&(z<zmax)
    for k in ['IS_PRIMARY','COORD_Z_VALID','NOT_AGN_V2','MASS_OK','SFR_OK','RE_SANE_u']:
        ok &= t[k]
    lum=factor(z[ok])*t['SII_6731_FLUX'][ok].astype(float)*1e-17
    rows=np.flatnonzero(ok)[(lum>1e39)&(lum<1e43)]
    data=t[rows]
valid=(data['Z_WARNING']==0)&np.isfinite(data['Z_ERR'])&(data['Z_ERR']>0)
pairs=[]
for line in ['6717','6731']:
    x=data['SII_'+line+'_FLUX'].astype(float)
    y=data['SII_'+line+'_FLUX_ERR'].astype(float)
    valid &= np.isfinite(x)&np.isfinite(y)&(y>0)
    pairs.append((x,y))
print(len(rows),valid.sum())
for x,y in pairs:
    for a in [x,y]:
        print(np.percentile(a[valid],[0,.01,1,50,99,99.99,100]))
    print(sum(valid&(x<0)),np.sort(y[valid])[-12:])
plt.rcParams.update({'font.family':'STIXGeneral','mathtext.fontset':'stix','font.size':15})
fig,axes=plt.subplots(2,2,figsize=(12,9),layout='constrained')
for j,(x,y) in enumerate(pairs):
    x,y=x[valid],y[valid]
    print('Flux 10-50, error > 1000:',sum((x>=10)&(x<=50)&(y>1000)))
    for i,ax in enumerate(axes[:,j]):
        ax.set_yscale('log')
        if j==0:
            ax.set_xscale('symlog',linthresh=10,linscale=.65)
            ticks=[-1e10,-1e7,-1e4,-10,10,1e4,1e7,1e9] if not i else [-100,-10,0,10,100,1000]
            ax.set_xticks(ticks,[str(int(v)) if abs(v)<=1000 else
                          '$'+('−' if v<0 else '')+'10^{'+str(int(np.log10(abs(v))))+'}$' for v in ticks])
            ax.set_xlim((-5e10,6e9) if not i else (-200,1200))
            ax.axvline(0,color='#888888',lw=.8,ls='--')
        else:
            ax.set_xscale('log')
            ax.set_xlim((.8,5e5) if not i else (.8,1200))
        ax.set_ylim(.3,3e11 if not i else 200)
        ax.set_axisbelow(True)
        ax.grid(which='major',color='#e7e7e7',lw=.65)
        ax.tick_params(which='both',direction='in',top=True,right=True,labelsize=13)
        ax.scatter(x,y,s=3 if not i else 1.5,lw=0,color='#215578',
                   alpha=.55 if not i else .28,rasterized=True)
        ax.set_title(['[S II] λ6716','[S II] λ6731'][j]+'   /   '+['Full range','Zoom'][i],fontsize=17)
unit=r' [$10^{-17}$ erg s$^{-1}$ cm$^{-2}$]'
fig.supxlabel('Flux'+unit,fontsize=18)
fig.supylabel('Flux error'+unit,fontsize=18)
for ext in ('png','pdf'):
    fig.savefig(out/('sdss_sii_flux_error.'+ext),dpi=210)
