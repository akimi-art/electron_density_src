"""Original 15+15 DR4 galaxies used for the fixed-mass density plot."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

root=Path(__file__).resolve().parents[2]/'results'
src=root/'sii_stacks_v3/fixed_mass_z'
edges=np.arange(1,7.01,.5)
counts=pd.DataFrame(dict(left=edges[:-1],right=edges[1:]))
plt.rcParams.update({'font.family':'STIXGeneral','mathtext.fontset':'stix','font.size':19,'axes.linewidth':1.6})
fig,ax=plt.subplots(figsize=(9,5),layout='constrained')
ids=set()
for i,color in enumerate(['#D98200','#DC143C'],1):
    t=pd.read_csv(src/f'members_{i}.csv')
    assert t.logM.between(9.5,9.9,inclusive='left').all()
    ids.update(t.id)
    n=np.histogram(t.z,edges)[0]
    assert n.sum()==len(t)==15
    counts[f'group_{i}']=n
    ax.bar(edges[:-1],n,width=.5,align='edge',color=color+'44',edgecolor=color,
           lw=1.8,label=rf'$z\sim {t.z.median():.0f}$  ($N={len(t)}$)')
    ax.plot(t.z,np.full(len(t),-.29),'|',color=color,ms=10,mew=1.5)
assert len(ids)==30 and 'goods-n-mediumjwst_26189' in ids
counts['N']=counts.group_1+counts.group_2
counts.to_csv(src/'redshift_histogram.csv',index=False)
print(counts.to_string(index=False))
for row in counts.itertuples():
    ax.text(row.left+.25,row.N+.12,str(row.N),ha='center',va='bottom',fontsize=16,color='black' if row.N else '.5')
ax.set(xlim=(1,7),ylim=(-.55,counts.N.max()+1.15),xlabel=r'Redshift $z$',ylabel='Number of galaxies')
ax.axhline(0,color='k',lw=1)
ax.xaxis.set_major_locator(MultipleLocator(1))
ax.xaxis.set_minor_locator(MultipleLocator(.5))
ax.yaxis.set_major_locator(MultipleLocator(1))
ax.tick_params(which='both',direction='in',top=True,right=True,length=6,width=1.4)
ax.legend(frameon=False,loc='upper right',fontsize=17)
for ext in ['png','pdf']:
    fig.savefig(root/'figure'/f'z_hist_fixed_mass_v3.{ext}',dpi=220)
