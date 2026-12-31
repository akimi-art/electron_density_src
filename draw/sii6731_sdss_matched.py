"""SDSS volume selection (build_sdss_sample.py, 11a) in the DR4 plot style."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import numpy as np

root=Path(__file__).resolve().parents[2]/'results'
out=root/'figure'
out.mkdir(exist_ok=True)
from sdss_sii_quality import factor, sdss_sample
z,lum,sel,visible,zmax=sdss_sample(apply_sky=True)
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
zz=np.linspace(.001,.4,600)
ax.plot(zz,np.log10(factor(zz)*1e-17),color='#172f42',lw=1.6)
ax.axhline(39,color='black',lw=2)
ax.axvline(zmax,color='black',lw=1.6)
ax.text(.04,.945,'Selected',transform=ax.transAxes,va='top',ha='left',
        fontsize=28,weight='bold',color='firebrick')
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