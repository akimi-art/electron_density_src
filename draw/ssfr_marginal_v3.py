"""Evaluate existing marginal fits at each local sSFR bin's median predictors."""
from pathlib import Path
import numpy as np
import pandas as pd
from astropy.io import fits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

root=Path(__file__).resolve().parents[2]/'results'
out=root/'sii_stacks_v3'
d=pd.read_csv(out/'ssfr_composition.csv').sort_values('x')
fits1=pd.read_csv(out/'manual_trends.csv').set_index('parameter')
s=fits.getdata(out/'dr7_stack_input.fits')
m,r=[s[k].astype(float) for k in ('sm_MEDIAN','sfr_MEDIAN')]
d['logne']=np.log10(d['ne'])
plt.rcParams.update({'font.family':'STIXGeneral','mathtext.fontset':'stix','font.size':16,'axes.linewidth':1.35})
fig,ax=plt.subplots(figsize=(9,6))
fig.subplots_adjust(left=.12,right=.97,bottom=.15,top=.96)
ax.errorbar(d.x,d.logne,xerr=np.array([d.x-d.left,d.right-d.x]),
            yerr=np.array([d.logne-np.log10(d.ne_lo),np.log10(d.ne_hi)-d.logne]),
            color='#202020',fmt='o',ms=6,capsize=3,lw=1.2,label='Observed stack',zorder=4)
both=np.ones(len(m),bool)
for name,v,color,marker,label in [('sfr',r,'#b83d29','^','SFR fit at median SFR'),
                                   ('mass',m,'#216899','s',r'$M_*$ fit at median $M_*$')]:
    t=fits1.loc[name]
    both &= (v>=t.x_min)&(v<=t.x_max)
    p=d[name+'50']
    valid=p.between(t.x_min,t.x_max)
    y=t.intercept_p50+t.slope_p50*(p-t.pivot)
    d[name+'_in_range']=valid
    d[name+'_logne']=y.where(valid)
    ax.plot(d.x,y.where(valid),marker+'-',color=color,lw=1.9,ms=7,label=label)
d['N_joint_range']=[np.sum(both&(r-m>=t.left)&(r-m<t.right)) for t in d.itertuples()]
d.to_csv(out/'ssfr_marginal_v3.csv',index=False)
ax.set(xlim=(-10.64,-8.36),ylim=(1.46,2.16),xlabel=r'$\log(\mathrm{sSFR}/\mathrm{yr}^{-1})$',ylabel=r'$\log(n_{\rm e}/\mathrm{cm}^{-3})$')
ax.set_xticks(np.arange(-10.4,-8.39,.4))
ax.xaxis.set_minor_locator(MultipleLocator(.1))
ax.yaxis.set_minor_locator(MultipleLocator(.05))
ax.tick_params(direction='in',which='both',top=True,right=True)
ax.legend(loc='lower right',frameon=False,fontsize=14)
for ext in ('png','pdf'):
    fig.savefig(root/'figure'/f'ssfr_marginal_v3.{ext}',dpi=220)
