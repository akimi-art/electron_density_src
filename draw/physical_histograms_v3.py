"""Per-property normalized distributions of the two final v3 samples."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, AutoMinorLocator, MaxNLocator

from physical_samples_v3 import out, s, j, local, high, panels

plt.rcParams.update({'font.family':'STIXGeneral','mathtext.fontset':'stix','font.size':19,'axes.linewidth':1.6})
fig=plt.figure(figsize=(15,8.9))
grid=fig.add_gridspec(2,6,left=.084,right=.985,top=.9,bottom=.105,wspace=.44,hspace=.38)
axes=[fig.add_subplot(grid[0,:3]),fig.add_subplot(grid[0,3:]),
      *[fig.add_subplot(grid[1,i:i+2]) for i in (0,2,4)]]
tables=[]
stats=[]
handles=[]
for i,(ax,(name,lo,hi,width,step,label)) in enumerate(zip(axes,panels)):
    edges=np.round(np.linspace(lo,hi,round((hi-lo)/width)+1),8)
    table=pd.DataFrame(dict(quantity=name,left=edges[:-1],right=edges[1:]))
    peak=0
    for k,(vals,z,tag,color) in enumerate([(local[i],s['Z'],'local','#202020'),(high[i],j['z_Spec'],'high_z','#b21d35')]):
        good=np.isfinite(vals)
        x=vals[good]
        n=len(x)
        counts=np.histogram(x,edges)[0]
        assert counts.sum()==n, (name,x.min(),x.max())
        pc=counts/n*100
        peak=max(peak,pc.max())
        table[tag+'_n']=counts
        table[tag+'_pct']=pc
        stats.append([name,tag,n,width,np.median(z[good]),*np.percentile(x,[16,50,84])])
        ax.stairs(pc,edges,fill=True,color=color,alpha=.105)
        h=ax.stairs(pc,edges,color=color,lw=2.05,baseline=None)
        if i==0: handles.append(h)
        right=i==1
        ax.text(.965 if right else .035,.95-.12*k,f'$N$ = {n:,}',color=color,
                ha='right' if right else 'left',va='top',transform=ax.transAxes,fontsize=16)
    tables.append(table)
    ax.set(xlim=(lo,hi),ylim=(0,peak*1.16))
    ax.set_xlabel(label,fontsize=21,labelpad=5)
    ax.xaxis.set_major_locator(MultipleLocator(step))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5,integer=True))
    ax.xaxis.set_minor_locator(AutoMinorLocator())
    ax.yaxis.set_minor_locator(AutoMinorLocator())
    ax.tick_params(which='both',direction='in',top=True,right=True,pad=5)
    ax.tick_params(which='major',length=7,width=1.5)
    ax.tick_params(which='minor',length=3.5,width=1)
fig.supylabel('Fraction of galaxies per bin (%)',x=.009,y=.51,fontsize=24)
fig.legend(handles,[r'$z\sim 0$',r'$z\sim 1$–$7$'],loc='upper center',ncol=2,
           frameon=False,fontsize=22,handlelength=2.4,columnspacing=3,bbox_to_anchor=(.53,1.004))
for ext in ('png','pdf'):
    fig.savefig(out/f'physical_histograms_v3.{ext}',dpi=210)
pd.concat(tables,ignore_index=True).to_csv(out/'physical_histograms_v3.csv',index=False)
summary=pd.DataFrame(stats,columns='quantity sample N bin_dex median_z p16 median p84'.split())
summary.to_csv(out/'physical_histograms_v3_summary.csv',index=False)
print(summary.to_string(index=False))
