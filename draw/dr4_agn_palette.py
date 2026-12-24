"""Compare BPT marker palettes in the crowded portion of the diagram."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
out=Path(__file__).resolve().parents[2]/'results/figure'
d=pd.read_csv(out/'dr4_agn_flags.csv').query('in_SDSS_axes')
plt.rcParams.update({'font.family':'STIXGeneral','font.size':15})
fig,axs=plt.subplots(2,2,figsize=(12,7.5),sharex=True,sharey=True,layout='constrained')
for ax,(name,red,blue) in zip(axs.flat,[
    ('A   Previous','#B22222','#4477AA'),('B   Tol Bright','#EE6677','#4477AA'),
    ('C   Tol Muted','#CC6677','#332288'),('D   Rose / navy','#CC6677','#17466C')]):
    for k,c in enumerate([red,'#707070']):
        a=d[d.BPT_CLASS_Ka03==k]
        ax.scatter(a.log_N2Ha,a.log_O3Hb,c=c,s=17,lw=0,alpha=.68)
    u=np.linspace(-1.95,-.35,500)
    ax.plot(u,.61/(u-.05)+1.3,color='k',lw=1.6)
    for k,m,size in [('Broad','*',285),('Narrow','^',125),('X-ray','D',98)]:
        a=d[d[k]]
        ax.scatter(a.log_N2Ha,a.log_O3Hb,s=size,marker=m,facecolors=blue,edgecolors='white',lw=.6,zorder=5)
    ax.set(xlim=(-1.95,-.35),ylim=(.2,1.19))
    ax.set_title(f'{name}     {red}  /  {blue}')
    ax.tick_params(direction='in',top=True,right=True)
fig.supxlabel(r'$\log([\mathrm{N\,II}]\lambda6584/\mathrm{H}\alpha)$')
fig.supylabel(r'$\log([\mathrm{O\,III}]\lambda5007/\mathrm{H}\beta)$')
for ext in ['png','pdf']:fig.savefig(out/('dr4_agn_palette.'+ext),dpi=190)
