"""Compare independently located bends on the same local sSFR bins."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator,MultipleLocator

root=Path(__file__).resolve().parents[2]/'results'
out=root/'sii_stacks_v3'
d=pd.read_csv(out/'ssfr_composition.csv').sort_values('x')
x=d.x.to_numpy()
ys=[np.log10(d['ne'].to_numpy()),d.sfr50.to_numpy(),d.mass50.to_numpy()]
names=['log_ne','log_SFR','log_M']
colors=['#202733','#b34427','#216592']
labels=[r'$\log(n_{\rm e}/\mathrm{cm}^{-3})$',r'$\log(\mathrm{SFR}/[M_\odot\,\mathrm{yr}^{-1}])$',r'$\log(M_*/M_\odot)$']
def fit(x,y,flat):
    # Same grid and equal weighting per bin as ssfr_turnover_v3.
    k=np.arange(x[2],x[-3],.002)
    dx=x[None,:]-k[:,None]
    a=np.stack([np.ones_like(dx),np.minimum(dx,0),np.maximum(dx,0)],axis=-1)
    if flat: a=a[:,:,:2]
    pars=np.linalg.pinv(a)@y
    j=np.argmin(((y-(a@pars[:,:,None])[:,:,0])**2).sum(axis=1))
    return k[j],*pars[j,:2],0 if flat else pars[j,2]

rows=[]
for i,y in enumerate(ys):
    k,b,l,r=fit(x,y,i==0)
    loo=[fit(np.delete(x,j),np.delete(y,j),i==0)[0] for j in range(len(x))]
    rows.append([names[i],k,b,l,r,min(loo),max(loo)])
table=pd.DataFrame(rows,columns='quantity break_x value slope_left slope_right loo_min loo_max'.split())
print(table.to_string(index=False))
table.to_csv(out/'ssfr_break_v3.csv',index=False)
plt.rcParams.update({'font.family':'STIXGeneral','mathtext.fontset':'stix','font.size':16,'axes.linewidth':1.35})
fig,axes=plt.subplots(3,1,figsize=(8.6,9.0),sharex=True,gridspec_kw={'height_ratios':[1.22,1,1]})
fig.subplots_adjust(left=.154,right=.975,top=.98,bottom=.09,hspace=.035)
for i,(ax,row,y,color) in enumerate(zip(axes,rows,ys,colors)):
    _,k,b,l,r,*_=row
    ax.axvspan(x[4],x[5],color='#8596a7',alpha=.13,lw=0)
    ax.axvline(rows[0][1],ls=(0,(3,3)),color='#687581',lw=1.15,zorder=1)
    xx=np.array([x[0],k,x[-1]])
    yy=b+np.minimum(xx-k,0)*l+np.maximum(xx-k,0)*r
    ax.plot(xx,yy,color=color,lw=2.3,zorder=2)
    ax.scatter(k,b,s=86,marker='D',facecolor='white',edgecolor=color,lw=1.8,zorder=5)
    ax.errorbar(x,y,xerr=np.array([x-d.left,d.right-x]),
                yerr=np.array([y-np.log10(d.ne_lo),np.log10(d.ne_hi)-y]) if i==0 else None,
                fmt='o',color=color,ms=6.5,lw=1.1,capsize=3,zorder=3)
    ax.set_ylabel(labels[i],fontsize=18)
    ax.set_ylim([(1.52,2.21),(-.33,.71),(8.48,10.67)][i])
    ax.yaxis.set_major_locator(MultipleLocator([.2,.2,.5][i]))
    ax.yaxis.set_minor_locator(AutoMinorLocator(2))
    ax.tick_params(which='both',direction='in',top=True,right=True)
    ax.tick_params(which='major',length=6,width=1.2)
    ax.tick_params(which='minor',length=3,width=1)
    ax.text(.035,.87 if i!=2 else .14,['(a)  Stacked density','(b)  Median SFR','(c)  Median stellar mass'][i],
            transform=ax.transAxes,color=color,fontsize=16)
    ax.annotate(r'$x_{\rm b}='+f'{k:.2f}'+r'$',xy=(k,b),xytext=(12,22 if i==0 else 11),textcoords='offset points',color=color,fontsize=15)
axes[-1].set_xlim(-10.63,-8.37)
axes[-1].set_xticks(np.arange(-10.4,-8.39,.4))
axes[-1].xaxis.set_minor_locator(MultipleLocator(.1))
axes[-1].set_xlabel(r'$x=\log(\mathrm{sSFR}/\mathrm{yr}^{-1})$',fontsize=20)
for ext in ('png','pdf'):
    fig.savefig(root/'figure'/f'ssfr_break_v3.{ext}',dpi=220)

# Common dex scale: translation only, preserving all fitted slopes.
plt.close(fig)
fig,ax=plt.subplots(figsize=(9.4,6.6))
fig.subplots_adjust(left=.12,right=.97,bottom=.15,top=.97)
ax.axhline(0,color='.77',lw=.9,ls=':',zorder=0)
ax.axvspan(min(table.break_x),max(table.break_x),color='#8392a2',alpha=.16,lw=0)
for i,(row,y,color,marker,label) in enumerate(zip(rows,ys,colors,['o','^','s'],
        [r'$n_{\rm e}$',r'$\mathrm{SFR}$',r'$M_\ast$'])):
    _,k,b,l,r,*_=row
    xx=np.array([x[0],k,x[-1]])
    yy=b+np.minimum(xx-k,0)*l+np.maximum(xx-k,0)*r-y[0]
    ax.plot(xx,yy,color=color,lw=2.15,zorder=2)
    err=np.array([y-np.log10(d.ne_lo),np.log10(d.ne_hi)-y]) if i==0 else None
    if i==0:
        err[:,0]=0
    ax.errorbar(x,y-y[0],xerr=np.array([x-d.left,d.right-x]),yerr=err,fmt=marker,
                color=color,ms=[6,7,6][i],capsize=3,lw=1.15,zorder=5-i,
                label=label+rf'   ($x_{{\rm b}}={k:.2f}$)')
    ax.scatter(k,b-y[0],marker='D',s=86,edgecolor=color,facecolor='white',lw=1.9,zorder=6)
ax.legend(loc='lower left',frameon=False,fontsize=16,handlelength=2.1,borderpad=.7)
ax.set(xlim=(-10.65,-8.35),ylim=(-1.72,.91))
ax.set_xticks(np.arange(-10.6,-8.39,.2))
ax.xaxis.set_minor_locator(MultipleLocator(.1))
ax.yaxis.set_minor_locator(MultipleLocator(.1))
ax.tick_params(which='both',direction='in',top=True,right=True)
ax.tick_params(which='major',length=7,width=1.3)
ax.tick_params(which='minor',length=3.5,width=1)
ax.set_xlabel(r'$x=\log(\mathrm{sSFR}/\mathrm{yr}^{-1})$',fontsize=20)
ax.set_ylabel(r'Change from the lowest sSFR bin (dex)',fontsize=18)
for ext in ('png','pdf'):
    fig.savefig(root/'figure'/f'ssfr_break_overlay_v3.{ext}',dpi=220)
