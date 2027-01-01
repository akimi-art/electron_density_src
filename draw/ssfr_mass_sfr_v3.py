"""Local mass–SFR distribution and the conditional medians in sSFR bins."""
from pathlib import Path
import numpy as np
import pandas as pd
from astropy.io import fits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.ticker import MultipleLocator

root=Path(__file__).resolve().parents[2]/'results'
out=root/'sii_stacks_v3'
s=fits.getdata(out/'dr7_stack_input.fits')
m,r=[s[k].astype(float) for k in ('sm_MEDIAN','sfr_MEDIAN')]
d=pd.read_csv(out/'ssfr_composition.csv').sort_values('x')
x=r-m
mask=(x>=d.left.min())&(x<d.right.max())
for t in d.itertuples():
    select=(x>=t.left)&(x<t.right)
    assert select.sum()==t.N and np.allclose([np.median(m[select]),np.median(r[select])],[t.mass50,t.sfr50])
print(mask.sum())
plt.rcParams.update({'font.family':'STIXGeneral','mathtext.fontset':'stix','font.size':16,'axes.linewidth':1.45})
fig,ax=plt.subplots(figsize=(9.6,7.6))
fig.subplots_adjust(left=.11,right=.92,bottom=.13,top=.96)
a,b=7.5,11.7
l,h=-1.9,2.3
bins=[np.linspace(a,b,85),np.linspace(l,h,85)]
counts,_,_=np.histogram2d(m[mask],r[mask],bins=bins)
im=ax.pcolormesh(*bins,np.ma.masked_equal(counts.T,0),cmap='Greys',norm=LogNorm(vmin=1,vmax=counts.max()),rasterized=True)
cb=fig.colorbar(im,ax=ax,pad=.035,fraction=.045)
cb.set_label(r'Galaxies per $0.05\times0.05$ dex bin',labelpad=10)
ax.set(xlim=(a,b),ylim=(l,h),aspect='equal')
for k in [-10.6,-10.2,-9.8,-9.6,-9.4,-9.0,-8.6,-8.4]:
    bold=k==-9.6
    color='#165979' if bold else '#548eac'
    ax.plot([a,b],[a+k,b+k],color=color,ls='--',lw=1.9 if bold else 1,alpha=1 if bold else .78)
    if k not in (-9.8,-9.4,-8.6):
        xx=min(b-.23,h-k-.23)
        ax.text(xx,xx+k,f'−{abs(k):.1f}',rotation=45,ha='center',va='center',color=color,
                fontsize=15,bbox=dict(fc='white',ec='none',pad=.5,alpha=.94))
ax.plot(d.mass50,d.sfr50,'o-',ms=8,lw=2.6,color='white')
ax.plot(d.mass50,d.sfr50,'o-',ms=6.5,lw=1.9,color='#bd3024',mec='white',mew=.7,label='Medians by sSFR bin')
ax.plot([],[],ls='--',color='#165979',label=r'Constant $\log(\mathrm{sSFR}/\mathrm{yr}^{-1})$')
ax.legend(loc='upper left',frameon=False,fontsize=15)
ax.set_xlabel(r'$\log(M_*/M_\odot)$',fontsize=21)
ax.set_ylabel(r'$\log(\mathrm{SFR}/[M_\odot\,\mathrm{yr}^{-1}])$',fontsize=21)
for axis in [ax.xaxis,ax.yaxis]:
    axis.set_major_locator(MultipleLocator(.5))
    axis.set_minor_locator(MultipleLocator(.1))
ax.tick_params(which='both',direction='in',top=True,right=True)
ax.tick_params(which='major',length=7,width=1.3)
ax.tick_params(which='minor',length=3,width=1)
ax.annotate('',xy=(10.46,-.98),xytext=(10.98,-1.50),arrowprops=dict(arrowstyle='->',lw=1.9,color='#165979'))
ax.text(10.97,-1.02,'Higher sSFR',rotation=45,ha='center',va='center',color='#165979',fontsize=15)
for ext in ('png','pdf'):
    fig.savefig(root/'figure'/f'ssfr_mass_sfr_v3.{ext}',dpi=220,bbox_inches='tight')
