"""Adjacent-bin contrasts in means of logarithms, local DR7."""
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
s=fits.getdata(out/'dr7_stack_input.fits')
m,r=[s[k].astype(float) for k in ('sm_MEDIAN','sfr_MEDIAN')]
x=r-m
d=pd.read_csv(out/'ssfr_composition.csv').sort_values('left')
vals=[]
for row in d.itertuples():
    take=(x>=row.left)&(x<row.right)
    assert take.sum()==row.N
    vals.append([y[take].mean() for y in (x,r,m)])
dx,dr,dm=np.diff(vals,axis=0).T
assert np.allclose(dx,dr-dm,atol=1e-12,rtol=0)
edges=d.left.to_numpy()[1:]
assert np.allclose(edges,d.right.to_numpy()[:-1])
pd.DataFrame(dict(boundary=edges,N_left=d.N.to_numpy()[:-1],N_right=d.N.to_numpy()[1:],
                  delta_log_sSFR=dx,delta_log_SFR=dr,delta_log_M=dm,minus_delta_log_M=-dm)
             ).to_csv(out/'ssfr_changes_v3.csv',index=False)
plt.rcParams.update({'font.family':'STIXGeneral','mathtext.fontset':'stix','font.size':17,'axes.linewidth':1.35})
fig,ax=plt.subplots(figsize=(10,5.8))
fig.subplots_adjust(left=.11,right=.98,top=.84,bottom=.19)
red,blue='#b73b30','#22699a'
ax.axhline(0,lw=1.2,color='k')
ax.bar(edges-.044,dr,width=.081,color=red)
ax.bar(edges+.044,-dm,width=.081,color=blue)
ax.plot(edges,dx,'D',ms=7,color='#202020',mec='white',mew=.9)
ax.set_xticks(edges)
ax.set_xlim(-10.53,-8.47)
ax.set_ylim(-.103,.306)
ax.yaxis.set_major_locator(MultipleLocator(.1))
ax.yaxis.set_minor_locator(MultipleLocator(.05))
ax.tick_params(direction='in',top=True,right=True,which='both')
ax.set_ylabel('Change between adjacent bins (dex)',fontsize=18)
ax.set_xlabel(r'Shared bin boundary in $\log(\mathrm{sSFR}/\mathrm{yr}^{-1})$',fontsize=18,labelpad=8)
ax.legend(handles=[ax.lines[1],*ax.containers],labels=[r'$\Delta\langle\log\mathrm{sSFR}\rangle$',r'$\Delta\langle\log\mathrm{SFR}\rangle$',r'$-\Delta\langle\log M_*\rangle$'],loc='lower center',bbox_to_anchor=(.5,1.015),ncol=3,frameon=False,fontsize=18,handlelength=1.2)
for ext in ['png','pdf']:
    fig.savefig(root/'figure'/f'ssfr_changes_v3.{ext}',dpi=210)
