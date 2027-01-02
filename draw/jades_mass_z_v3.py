"""DR4 spectroscopic redshifts versus Nishigaki stellar masses in the v3 selection."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

root=Path(__file__).resolve().parents[2]/'results'
d=pd.read_csv(root/'jades_v3/selected.csv',float_precision='round_trip')
assert d.GALAXY_ID.is_unique
d=d[np.isfinite(d.logM)&np.isfinite(d.z_Spec)]
plt.rcParams.update({'font.family':'STIXGeneral','mathtext.fontset':'stix','font.size':20,
                     'axes.linewidth':1.6,'axes.labelsize':24})
def style(ax):
    ax.set_xlim(.6,7.4)
    ax.set_ylabel(r'$\log(M_*/M_\odot)$')
    ax.xaxis.set_major_locator(MultipleLocator(1))
    ax.xaxis.set_minor_locator(MultipleLocator(.2))
    ax.tick_params(which='both',direction='in',top=True,right=True)
    ax.tick_params(which='major',length=8,width=1.5)
    ax.tick_params(which='minor',length=4,width=1)
def save(fig,name):
    for ext in ('pdf','png'):
        fig.savefig(root/'figure'/f'{name}.{ext}',dpi=220)
    plt.close(fig)

fig,ax=plt.subplots(figsize=(10,6.6),layout='constrained')
style(ax)
ax.set(xlabel=r'Redshift $z$',ylim=(6,11))
ax.yaxis.set_minor_locator(MultipleLocator(.2))
ax.scatter(d.z_Spec,d.logM,s=29,c='#252525',alpha=.72,linewidths=0)
ax.text(.79,.87,fr'$N={len(d)}$',transform=ax.transAxes)
save(fig,'jades_mass_z_v3')

fig,axes=plt.subplots(2,1,figsize=(10,7.5),sharex=True,layout='constrained')
rows=[]
for ax,lo,hi in zip(axes,[9.5,9.3],[9.9,9.7]):
    style(ax)
    ax.set_ylim(9.02,10.2)
    ax.yaxis.set_major_locator(MultipleLocator(.2))
    ax.yaxis.set_minor_locator(MultipleLocator(.1))
    ax.axhspan(lo,hi,color='#5486b5',alpha=.10)
    ax.axvline(3,color='.43',ls=':',lw=1.5)
    use=d.logM.between(lo,hi,inclusive='left')
    bg=d[~use]
    ax.scatter(bg.z_Spec,bg.logM,s=22,c='.74',linewidths=0)
    for mask,left,right,col in [(d.z_Spec<3,.6,3,'#D98200'),(d.z_Spec>=3,3,7.4,'#DC143C')]:
        t=d[use&mask]
        q=t.logM.quantile([.16,.5,.84]).to_numpy()
        rows.append([lo,hi,left==.6,len(t),*q,t.z_Spec.median()])
        ax.scatter(t.z_Spec,t.logM,s=47,c=col,edgecolors='white',linewidths=.55,zorder=3)
        ax.hlines(q[1],left,right,color=col,ls='--',lw=1.6)
        ax.text((left+right)/2,10.065,fr'$N={len(t)}$   $\mathrm{{med}}={q[1]:.3f}$',
                ha='center',va='center',fontsize=16,bbox=dict(facecolor='white',edgecolor='none',pad=1))
    ax.text(7.28,9.074,f'{lo:.1f}–{hi:.1f}',ha='right',va='bottom',fontsize=15,color='#234e72')
axes[-1].set_xlabel(r'Redshift $z$')
save(fig,'jades_mass_z_ranges_v3')
table=pd.DataFrame(rows,columns='mass_lo mass_hi z_below_3 N mass16 mass50 mass84 z_median'.split())
table.to_csv(root/'figure/jades_mass_z_ranges_v3.csv',index=False)
print(table)
