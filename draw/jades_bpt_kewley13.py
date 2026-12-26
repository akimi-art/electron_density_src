"""Nishigaki DR4 trial: Kewley et al. 2013, arXiv:1307.0514 Eq. 1."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

out=Path(__file__).resolve().parents[2]/'results/figure'
d=pd.read_csv(out/'dr4_agn_flags.csv')
d=d[d.Nishigaki & d.quality_ok].copy()
assert d.Unique_ID.is_unique
x,y,z=d.log_N2Ha,d.log_O3Hb,d.z_Spec
assert np.isfinite([x,y,z]).all()
def curve(x,z):
    return .61/(x-.02-.1833*z)+1.2+.03*z
left=x<.02+.1833*z
d['K13_y']=curve(x.where(left),z)
d['K13_AGN']=~left | (y>=d.K13_y)
d['extrapolated']=z>3.5
d['Ka03_AGN']=d.BPT_CLASS_Ka03.eq(1)
d['external']=d.Broad|d['X-ray']
d['SF_without_external']=~d.K13_AGN & ~d.external
d.to_csv(out/'jades_agn_flags_before_lcut.csv',index=False)
d=d[d.logL6731>39].copy()
z=d.z_Spec
d.to_csv(out/'jades_bpt_kewley13.csv',index=False)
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
        g=parent[~parent.external]
        mid=(lo+hi)/2
        u=np.linspace(limits[0],min(limits[1],.019+.1833*mid),2000)
        ax.plot(u,curve(u,mid),**k13,zorder=2)
        if not wide:
            rows.append([lo,hi,len(g),g.Ka03_AGN.sum(),g.K13_AGN.sum(),parent.external.sum(),g.SF_without_external.sum(),g.extrapolated.sum()])
        for flag,c in enumerate(colors):
            a=g[g.K13_AGN==flag]
            ax.scatter(a.log_N2Ha,a.log_O3Hb,c=c,s=34,alpha=.76,lw=0)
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
pd.DataFrame(rows,columns='z_lo z_hi N Ka03_AGN K13_AGN excluded_external SF_without_external N_extrapolated'.split()).to_csv(out/'jades_bpt_kewley13_zbins.csv',index=False)
