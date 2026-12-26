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
from sdss_sii_quality import sdss_sample
z,lum,sel,visible,zmax=sdss_sample()
print(zmax,sel.sum(),visible[sel].sum(),visible.sum())
plt.rcParams.update({
    'font.family':'STIXGeneral','mathtext.fontset':'stix','font.size':20,    
    })
fig,ax=plt.subplots(figsize=(6,6),layout='constrained')
colors=["gray",'firebrick']
for i,mask in enumerate([~sel,sel]):
    m=visible&mask
    ax.scatter(z[m],lum[m],s=[2.0,2.0][i],c=colors[i],alpha=[.2,.2][i],lw=0,rasterized=True)
ax.set_axisbelow(True)
ax.grid(False)
ax.axhline(39,color='black',lw=2)
ax.axvline(zmax,color='black',lw=1.6)
ax.text(zmax+.006,41.83,rf'$z_{{\rm max}}={zmax:.4f}$',va='top')
handles=[Line2D([],[],ls='',marker='o',color=colors[i],ms=7) for i in [1,0]]
ax.legend(handles,['Selected','Unselected'],loc='lower right',frameon=False,handlelength=1.6,borderaxespad=.8)
ax.set(xlim=(0,.4),ylim=(36,42),xlabel=r'Redshift $z$',
       ylabel=r'$\log [L(\mathrm{[S\,II]}\,\lambda6731)\,/\,{\rm erg\,s^{-1}}]$')
ax.set_yticks(range(37,43,2))
ax.yaxis.set_major_formatter('{x:g}')
ax.xaxis.set_minor_locator(MultipleLocator(.01))
ax.yaxis.set_minor_locator(MultipleLocator(.2))
ax.tick_params(which='both',direction='in',top=True,right=True,pad=6)
ax.tick_params(which='major',length=8,width=1.5,labelsize=28)
ax.tick_params(which='minor',length=4,width=1)
for spine in ax.spines.values():
    spine.set_linewidth(2)
for axis in (ax.xaxis,ax.yaxis):
    axis.label.set_size(25)
    axis.labelpad=8
for ext in ('png','pdf'):
    fig.savefig(out/('sdss_sii6731_vs_z.'+ext),dpi=220)
print('Saved to',out/'sdss_sii6731_vs_z.png')