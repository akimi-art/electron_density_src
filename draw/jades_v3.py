"""JADES v3 stages, before the luminosity threshold and after AGN removal."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
from matplotlib.lines import Line2D
from sdss_sii_quality import rebuilt_sample

out=Path(__file__).resolve().parents[2]/'results/jades_v3'
audit=pd.read_csv(out/'audit.csv')
d=audit.loc[audit.BPT_INPUT].copy()
z=d.z_Spec
d['K13_AGN']=d.BPT_CLASS.eq(1)
def curve(x,z):
    return .61/(x-.02-.1833*z)+1.2+.03*z
plt.rcParams.update({'font.family':'STIXGeneral','mathtext.fontset':'stix','font.size':23,'axes.linewidth':1.6})
colors=['firebrick','#969696']
k13=dict(color='black',lw=2.4)
edges=[0,2,4,8]
rows=[]
for wide in [False,True]:
    fig,axes=plt.subplots(1,3,figsize=(16,6.5),sharex=True,sharey=True)
    fig.subplots_adjust(left=.078,right=.99,bottom=.18,top=.98,wspace=0)
    limits=(-3.9,2.9,-1.2,2.1) if wide else (-2.5,.85,-.68,1.65)
    for ax,lo,hi in zip(axes,edges,edges[1:]):
        parent=d[(z>lo)&(z<=hi)]
        g=parent
        mid=(lo+hi)/2
        u=np.linspace(limits[0],min(limits[1],.019+.1833*mid),2000)
        ax.plot(u,curve(u,mid),**k13,zorder=2)
        if not wide:
            rows.append([lo,hi,len(g),g.K13_AGN.sum(),g.LZ_INPUT.sum(),g.SELECTED.sum(),g.EXTRAPOLATED.sum()])
        for flag,c in enumerate(colors):
            a=g[g.K13_AGN==flag]
            ax.scatter(a.BPT_X,a.BPT_Y,c=c,s=34,alpha=.76,lw=0)
        ax.axis(limits)
        ax.set_xticks([-3,-2,-1,0,1,2] if wide else [-2,-1,0])
        ax.set_yticks([-1,0,1,2] if wide else [-.5,0,.5,1,1.5])
        ax.yaxis.set_major_formatter(lambda y, _: f"{y:.1f}" if y in (0, 1) else "")
        ax.tick_params(direction='in',top=True,right=True,width=1.6,length=7,pad=7,labelsize=25)
        ax.text(.045,.955,rf'${lo}<z\leq {hi}$',transform=ax.transAxes,va="top",fontsize=27)
        ax.text(.055,.055,'Selected',transform=ax.transAxes,va='bottom',ha='left',
                color=colors[0],fontsize=28,weight='bold')
    fig.supxlabel(r'$\log([\mathrm{N\,II}]\,\lambda6584/\mathrm{H}\alpha)$',y=.012,fontsize=30)
    fig.supylabel(r'$\log([\mathrm{O\,III}]\,\lambda5007/\mathrm{H}\beta)$',x=.005,y=.58,fontsize=30)
    for ext in ['png','pdf']:
        fig.savefig(out/('jades_bpt_kewley13'+('_full' if wide else '')+'.'+ext),dpi=180)
    plt.close(fig)
pd.DataFrame(rows,columns='z_lo z_hi BPT_input removed retained selected extrapolated'.split()).to_csv(out/'zbins.csv',index=False)
sample=audit[audit.LZ_INPUT]
sel=sample.SELECTED
stem='jades_sii6731_vs_z'
plt.rcParams.update({'font.family':'STIXGeneral','mathtext.fontset':'stix','font.size':20})
fig,ax=plt.subplots(figsize=(6,6),layout='constrained')

for mask,color in [(~sel,'gray'),(sel,'firebrick')]:
    g=sample.loc[mask]
    layer=ax.scatter(g.z_Spec,g.logL6731,s=19,color=color,alpha=.85,lw=.24,edgecolors='white')

ax.set(xlim=(0,7.84),ylim=(36,42),xlabel=r'Redshift $z$',
       ylabel=r'$\log [L(\mathrm{[S\,II]}\,\lambda6731)\,/\,{\rm erg\,s^{-1}}]$')
ax.tick_params(which='both',direction='in',top=True,right=True,pad=6)
ax.tick_params(which='major',length=8,width=1.5,labelsize=28)
ax.tick_params(which='minor',length=4,width=1)
for spine in ax.spines.values():
    spine.set_linewidth(2)
for axis in (ax.xaxis,ax.yaxis):
    axis.label.set_size(25)
    axis.labelpad=8
    axis.set_minor_locator(MultipleLocator(.2))
ax.grid(False)
ax.set_yticks(range(37,43,2))
ax.text(.04,.945,'Selected',transform=ax.transAxes,va='top',ha='left',
        fontsize=28,weight='bold',color='firebrick')
def save(suffix):
    for ext in ['png','pdf']:
        fig.savefig(out/f'{stem}{suffix}.{ext}',dpi=220)
ax.axhline(39,color='black',lw=2,zorder=.9)
save('')
zs,ls,_,visible,_=rebuilt_sample()
ax.scatter(zs[visible],ls[visible],s=.55,c='#858585',lw=0,alpha=.065,rasterized=True,zorder=.65)
dot=Line2D([],[],ls='',marker='o',ms=6,color='#858585')
ax.legend([dot],[f'SDSS ({visible.sum():,})'],loc='lower right',frameon=False)
save('_sdss_overlay')
plt.close(fig)
