"""Compare trial lower luminosity cuts with fixed redshift selections."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sdss_sii_quality import sdss_sample
out=Path(__file__).resolve().parents[2]/'results/figure'
d=pd.read_csv(out/'dr4_sii_selected.csv')
z,L,sel,_,zmax=sdss_sample()
edges=[0,1,2,3,4,5,6,8]
samples=[('SDSS',L[sel])]
for lo,hi in zip(edges,edges[1:]):
    g=d[d.z_Spec.between(lo,hi,inclusive='right')]
    samples.append((rf'${lo}<z\leq {hi}$',g.logL6731.values,g.logL6731[g.Nishigaki].values))
cuts=[39,39.5,40,40.5]
line_color='#555555'
plt.rcParams.update({'font.family':'STIXGeneral','mathtext.fontset':'stix','font.size':15})
fig,axs=plt.subplots(2,4,figsize=(15,7.4),sharex=True,sharey=True)
fig.subplots_adjust(left=.07,right=.986,bottom=.12,top=.885,wspace=.06,hspace=.1)
rows=[]
for ax,(label,*arrays) in zip(axs.flat,samples):
    for j,a in enumerate(arrays):
        name='SDSS' if label=='SDSS' else ['DR4','Nishigaki'][j]
        ax.hist(a,bins=np.linspace(37.5,43,23),weights=np.full(len(a),100/len(a)),histtype='stepfilled' if not j else 'step',color=['#adb9c2','#152e45'][j],lw=1.9,label=name)
        for cut in cuts:
            b=a[a>cut]
            rows.append([name,label,len(a),cut,len(b),round(100*len(b)/len(a),1),round(np.median(b),2) if len(b) else np.nan])
    for x in cuts:
        ax.axvline(x,color=line_color,ls='--',lw=1.45)
    ax.text(.04,.95,label,transform=ax.transAxes,va='top',bbox=dict(fc='white',ec='none',pad=1))
    ax.tick_params(direction='in',top=True,right=True)
    ax.set(xticks=range(38,43),xlim=(37.5,43))
axs.flat[0].set_ylim(0,axs.flat[0].get_ylim()[1]*1.23)
fig.legend([*axs.flat[1].patches[:2],axs.flat[1].lines[0]],["SDSS or DR4","Nishigaki","Luminosity cuts (39.0, 39.5, 40.0, 40.5)"],ncol=3,loc="upper center",frameon=False)
fig.supxlabel(r'$\log\,(L_{[\mathrm{S\,II}]\,6731}\,/\,\mathrm{erg\,s}^{-1})$',fontsize=20)
fig.supylabel('Fraction per 0.25 dex (%)',fontsize=18)
for ext in ['png','pdf']:fig.savefig(out/f'sii_lcut_trial.{ext}',dpi=180)
r=pd.DataFrame(rows,columns='sample bin total cut retained percent median'.split())
r.to_csv(out/'sii_lcut_trial.csv',index=False)
print(r.pivot(index=['sample','bin'],columns='cut',values='retained'))
print(r[r.cut==40])
