"""SDSS volume selection (build_sdss_sample.py, 11a) in the DR4 plot style."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
from matplotlib.lines import Line2D
import numpy as np

root=Path(__file__).resolve().parents[2]/'results'
out=root/'figure'
out.mkdir(exist_ok=True)
from sdss_sii_quality import factor, sdss_sample
z,lum,sel,visible,zmax=sdss_sample()
print(zmax,sel.sum(),visible[sel].sum(),visible.sum())
plt.rcParams.update({'font.family':'STIXGeneral','mathtext.fontset':'stix','font.size':15})
fig,ax=plt.subplots(figsize=(8,6.3),layout='constrained')
colors=['#717171','#c33e22']
for i,mask in enumerate([~sel,sel]):
    m=visible&mask
    ax.scatter(z[m],lum[m],s=[2.0,2.0][i],c=colors[i],alpha=[.2,.2][i],lw=0,rasterized=True)
ax.set_axisbelow(True)
ax.grid(True, which='major', color='#e7e7e7', linewidth=.6)
zz=np.linspace(.001,.4,600)
ax.plot(zz,np.log10(factor(zz)*1e-17),color='#172f42',lw=1.6,ls='-')
ax.axhline(39,color='black',lw=2)
ax.axvline(zmax,color='black',lw=1.6)
ax.text(zmax+.006,41.83,rf'$z_{{\rm max}}={zmax:.4f}$',va='top',fontsize=16)
ax.text(.39,39.06,'SDSS',ha='right',va='bottom',fontsize=16)
handles=[Line2D([],[],ls='',marker='o',color=colors[i],ms=7) for i in [1,0]]
ax.text(.043,np.log10(factor(.043)*1e-17)-.14,
        r'$F=10^{-17}$ erg s$^{-1}$ cm$^{-2}$',rotation=31,
        rotation_mode='anchor',va='top',fontsize=16,color='#172f42',
        bbox=dict(facecolor='white',alpha=.8,edgecolor='none',pad=1))
ax.legend(handles,['Selected sample','Other SDSS galaxies'],loc='lower right',frameon=False,fontsize=16,handlelength=1.6,borderaxespad=.8)
ax.set(xlim=(0,.4),ylim=(36,42),xlabel=r'Redshift $z$',
       ylabel=r'$\log [L(\mathrm{[S\,II]}\,\lambda6731)\,/\,{\rm erg\,s^{-1}}]$')
ax.set_yticks([36,37,38,39,40,41,42])
ax.yaxis.set_major_formatter('{x:g}')
ax.xaxis.set_minor_locator(MultipleLocator(.01))
ax.yaxis.set_minor_locator(MultipleLocator(.2))
ax.tick_params(which='both',direction='in',top=True,right=True,pad=6)
ax.tick_params(which='major',length=6,width=1,labelsize=16)
ax.tick_params(which='minor',length=3,width=.7)
for axis in (ax.xaxis,ax.yaxis):
    axis.label.set_size(21)
    axis.labelpad=8
for ext in ('png','pdf'):
    fig.savefig(out/('sdss_sii6731_vs_z.'+ext),dpi=220)
print('Saved to',out/'sdss_sii6731_vs_z.png')