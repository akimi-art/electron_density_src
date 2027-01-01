"""Local sSFR bins: absolute median log SFR and log stellar mass."""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

root=Path(__file__).resolve().parents[2]/'results'
d=pd.read_csv(root/'sii_stacks_v3/ssfr_composition.csv').sort_values('x')
peak=d.loc[d.sfr50.idxmax()]
print(peak[['x','left','right','sfr50','mass50']])
plt.rcParams.update({'font.family':'STIXGeneral','mathtext.fontset':'stix','font.size':17,'axes.linewidth':1.4})
fig,ax=plt.subplots(figsize=(9,6.3))
fig.subplots_adjust(left=.135,right=.868,bottom=.157,top=.955)
right=ax.twinx()
red,blue='#b22e32','#206599'
ax.axvline(-9.6,ls=(0,(5,4)),color='#666666',lw=1.5)
ax.set_xlim(-10.65,-8.35)
ax.set_xticks([-10.4,-10.0,-9.6,-9.2,-8.8,-8.4])
ax.xaxis.set_minor_locator(MultipleLocator(.1))
ax.set_xlabel(r'$\log(\mathrm{sSFR}/\mathrm{yr}^{-1})$',fontsize=21)
ax.tick_params(axis='x',which='both',top=True,direction='in')
for a,key,side,color,marker,limits,step,label in [
    (ax,'sfr50','left',red,'o',(-.85,1.15),.4,r'Median $\log(\mathrm{SFR}/[M_\odot\,\mathrm{yr}^{-1}])$'),
    (right,'mass50','right',blue,'s',(8.55,10.55),.4,r'Median $\log(M_*/M_\odot)$')]:
    a.set_ylim(limits)
    a.set_ylabel(label,color=color,fontsize=19,labelpad=9)
    a.tick_params(axis='y',which='both',colors=color,direction='in')
    a.yaxis.set_major_locator(MultipleLocator(step))
    a.yaxis.set_minor_locator(MultipleLocator(.1))
    a.tick_params(which='major',length=7,width=1.35)
    a.tick_params(which='minor',length=3.5,width=1)
    a.spines[side].set_color(color)
    a.spines['right' if side=='left' else 'left'].set_visible(False)
    a.hlines(d[key],d.left,d.right,color=color,lw=1.25)
    a.plot(d.x,d[key],marker+'-',ms=7.8,mec='white',mew=.8,lw=2,color=color)
ax.annotate('Peak median SFR',xy=(peak.x,peak.sfr50),xytext=(-10.39,-.48),
            ha='left',color=red,arrowprops=dict(arrowstyle='->',color=red,shrinkB=6,lw=1.4))
for ext in ('png','pdf'):
    fig.savefig(root/'figure'/f'ssfr_dual_v3.{ext}',dpi=220)
