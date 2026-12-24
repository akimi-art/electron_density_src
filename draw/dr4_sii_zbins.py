"""Compare disjoint DR4 samples in the same redshift bins as the median table."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import ks_2samp

out=Path(__file__).resolve().parents[2]/'results/figure'
d=pd.read_csv(out/'dr4_sii_selected.csv')
assert d.quality_ok.all() and d.Unique_ID.is_unique
edges=[0,1,2,3,4,5,6,8]
bins=np.linspace(37.6,42,23)
assert d.logL6731.between(*bins[[0,-1]]).all()
colors=['#bb4028','#37688c']
plt.rcParams.update({'font.family':'STIXGeneral','mathtext.fontset':'stix','font.size':14})
rows=[]
samples=[]
for lo,hi in zip(edges,edges[1:]):
    g=d[(d.z_Spec>lo)&(d.z_Spec<=hi)]
    a,b=[np.sort(g.loc[g.Nishigaki==flag,'logL6731']) for flag in (True,False)]
    ks=ks_2samp(a,b)
    samples.append((a,b))
    rows.append([lo,hi,len(a),len(b),np.median(a),np.median(b),np.median(a)-np.median(b),ks.statistic,ks.pvalue])
r=pd.DataFrame(rows,columns='z_lo z_hi n_N n_other median_N median_other delta_dex KS_D p'.split())
order=np.argsort(r.p.to_numpy())
r.loc[order,'p_Holm']=np.minimum(1,np.maximum.accumulate(r.p.to_numpy()[order]*np.arange(len(r),0,-1)))
for kind in ['hist','cdf']:
    fig,axs=plt.subplots(2,4,figsize=(14,7.3),sharex=True,sharey=True,layout='constrained')
    for ax,(a,b),row in zip(axs.flat,samples,r.itertuples()):
        lo,hi=row.z_lo,row.z_hi
        for i,x in enumerate([a,b]):
            if kind=='hist':
                counts=np.histogram(x,bins)[0]*100/len(x)
                ax.stairs(counts,bins,fill=True,color=colors[i],alpha=.13)
                ax.stairs(counts,bins,color=colors[i],lw=1.65)
            else:
                ax.step(np.r_[bins[0],x,bins[-1]],np.r_[0,np.arange(1,len(x)+1)/len(x),1],
                        where='post',color=colors[i],lw=1.9)
        ax.set_title(rf'${lo}<z\leq {hi}$',fontsize=17)
        for i,x in enumerate([a,b]):
            ax.text(.04,.96-.09*i,f'N = {len(x)}',color=colors[i],transform=ax.transAxes,va='top')
        if kind=='cdf':
            ax.text(.96,.05,f'$D = {row.KS_D:.3f}$\n$p_{{\\mathrm{{Holm}}}} = {row.p_Holm:.4f}$',transform=ax.transAxes,ha='right')
        ax.set_xlim(bins[0],bins[-1])
        ax.set_xticks([38,39,40,41,42])
        ax.grid(color='#e7e7e7',lw=.6)
        ax.set_axisbelow(True)
        ax.tick_params(direction='in',top=True,right=True)
    assert len(d)==sum(len(d[(d.z_Spec>l)&(d.z_Spec<=h)]) for l,h in zip(edges,edges[1:]))
    ax=axs.flat[-1]
    ax.axis('off')
    axs[0,0].set_ylim(0,1.04 if kind=='cdf' else 48)
    for i,label in enumerate(['Nishigaki (717)','Other DR4 (1,751)']):
        y=.84-.15*i
        ax.plot([.08,.24],[y,y],lw=3,color=colors[i],transform=ax.transAxes)
        ax.text(.29,y,label,transform=ax.transAxes,va='center',fontsize=16)
    ax.text(.08,.24,'D = maximum vertical gap\nbetween the two CDFs\nHolm-adjusted KS p-values\nacross 7 redshift bins' if kind=='cdf' else 'Bin width = 0.2 dex\nEach sample sums to 100%',transform=ax.transAxes)
    fig.supxlabel(r'$\log [L(\mathrm{[S\,II]}\,\lambda6731)\,/\,{\rm erg\,s^{-1}}]$',fontsize=19)
    fig.supylabel('Cumulative fraction' if kind=='cdf' else 'Fraction per bin (%)',fontsize=18)
    for ext in ('png','pdf'):
        fig.savefig(out/f'dr4_sii_zbins_{kind}.{ext}',dpi=200)
print(r.to_string(index=False))
r.to_csv(out/'dr4_sii_zbins.csv',index=False)
