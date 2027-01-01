"""Local v3 diagnostics. Equal bin weights in descriptive log-log fits."""
from pathlib import Path
import numpy as np
import pandas as pd
from astropy.io import fits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator
from sii_fit_v3 import ratio,logn

root=Path(__file__).resolve().parents[2]/'results'
out=root/'sii_stacks_v3'
d=pd.read_csv(out/'manual_bins.csv').query("parameter=='ssfr' and sample=='local'").copy()
c=pd.read_csv(root/'sdss_v3/completeness.csv').query("quantity=='logsSFR'")
s=fits.getdata(out/'dr7_stack_input.fits')
m,r,a,b=[s[k].astype(float) for k in ('sm_MEDIAN','sfr_MEDIAN','SII_6717_FLUX','SII_6731_FLUX')]
x=r-m
rng=np.random.default_rng(6731)
def convert(v):
    return np.interp(v,ratio[::-1],logn[::-1],left=np.nan,right=np.nan)
cuts={'mass':(m,[9,9.5,10,10.5]),'sfr':(r,[-.5,0,.5,1])}
rows=[]
for i,t in d.iterrows():
    mask=(x>=t.left)&(x<t.right)
    assert mask.sum()==t.N and np.isclose(a[mask].sum()/b[mask].sum(),t.R)
    sub=c[c.center.between(t.left,t.right)]
    assert len(sub)==2
    d.loc[i,'retained']=sub.after.sum()/sub.before.sum()
    for key,(v,edges) in cuts.items():
        d.loc[i,[key+q for q in ('16','50','84')]]=np.percentile(v[mask],[16,50,84])
        for lo,hi in zip(edges,edges[1:]):
            idx=np.flatnonzero(mask&(v>=lo)&(v<hi))
            n=len(idx)
            if n<100: continue
            u,w=a[idx],b[idx]
            est=convert(u.sum()/w.sum())
            boot=[]
            for _ in range(20):
                ix=rng.integers(n,size=(25,n))
                boot.extend(u[ix].sum(1)/w[ix].sum(1))
            low,high=convert(np.percentile(boot,[84,16]))
            rows.append([key,lo,hi,t.left,t.right,n,np.median(x[idx]),est,low,high])
g=pd.DataFrame(rows,columns='key lo hi left right N x y low high'.split())
g.to_csv(out/'ssfr_slices.csv',index=False)
d.to_csv(out/'ssfr_composition.csv',index=False)
X=d.x.to_numpy()
Y=np.log10(d['ne'].to_numpy())
def model(x,y,kind):
    best=np.inf
    for k in ([0.] if kind=='line' else np.arange(x[2],x[-3],.002)):
        def design(z,k=k):
            if kind=='line': return np.c_[np.ones_like(z),z+10]
            left=np.minimum(z-k,0)
            if kind=='flat': return np.c_[np.ones_like(z),left]
            return np.c_[np.ones_like(z),left,np.maximum(z-k,0)]
        coef=np.linalg.lstsq(design(x),y,rcond=None)[0]
        rss=np.sum((design(x)@coef-y)**2)
        if rss<best:
            best=rss
            result=(design,coef,k)
    return result
models=[]
grid=np.linspace(-10.6,-8.4,400)
pred={}
for kind in ['line','flat','broken']:
    design,coef,k=model(X,Y,kind)
    pred[kind]=design(grid)@coef
    err=[]
    for i in range(len(X)):
        f,p,_=model(np.delete(X,i),np.delete(Y,i),kind)
        err.append((f(X[i:i+1])@p)[0]-Y[i])
    models.append([kind,k if kind!='line' else np.nan,coef[1],coef[-1] if kind!='flat' else 0,np.sqrt(np.mean(np.square(err)))])
stats=pd.DataFrame(models,columns='model break_x slope1 slope2 loo_rmse'.split())
stats.to_csv(out/'ssfr_models.csv',index=False)
print(stats)
print(d[['x','mass50','sfr50','retained']].round(3))
print(g.pivot(index='left',columns=['key','lo'],values='y').round(2))
plt.rcParams.update({'font.family':'STIXGeneral','mathtext.fontset':'stix','font.size':16,'axes.linewidth':1.3})
fig,axes=plt.subplots(2,3,figsize=(15,8.3),sharex=True)
fig.subplots_adjust(left=.068,right=.985,bottom=.115,top=.945,wspace=.22,hspace=.24)
br=stats.break_x.iloc[1]
blue='#21689b'
for ax in axes.flat:
    ax.axvline(br,color='#939ba2',lw=1.2,ls=':',zorder=0)
    ax.set_xlim(-10.62,-8.38)
    ax.set_xticks([-10.4,-10,-9.6,-9.2,-8.8,-8.4][:-1])
    ax.xaxis.set_minor_locator(AutoMinorLocator())
    ax.yaxis.set_minor_locator(AutoMinorLocator())
    ax.tick_params(which='both',direction='in',top=True,right=True)
for ax in axes[0]:
    ax.set_ylim(1.1,2.4)
    ax.errorbar(X,Y,yerr=np.array([Y-np.log10(d.ne_lo),np.log10(d.ne_hi)-Y]),xerr=np.array([X-d.left,d.right-X]),fmt='o',ms=5,color='k' if ax==axes[0,0] else '#a9adb0',capsize=2,lw=1.25,zorder=2)
ax=axes[0,0]
ax.plot(grid,pred['line'],'--',color='#96704c',label='Single slope')
ax.plot(grid,pred['flat'],color=blue,lw=2.5,label='Rise + plateau')
ax.legend(frameon=False,loc='upper left',fontsize=13)
ax.set_title('All local bins')
ax.set_ylabel(r'$\log(n_{\rm e}/\mathrm{cm}^{-3})$')
for col,(key,label) in enumerate([('mass',r'$\log(M_*/M_\odot)$'),('sfr',r'$\log(\mathrm{SFR}/[M_\odot\,\mathrm{yr}^{-1}])$')],1):
    ax=axes[0,col]
    ax.set_title('By '+label)
    for (lo,h),color,mark in zip(g[g.key==key].groupby('lo'),[blue,'#168367','#bd4728'],['o','s','^']):
        ax.errorbar(h.x,h.y,yerr=np.array([h.y-h.low,h.high-h.y]),fmt=mark+'-',color=color,ms=4.5,lw=1.45,capsize=2,label=f'{lo:g} to {lo+.5:g}')
    ax.legend(loc='lower right',frameon=False,fontsize=12,handlelength=1.5)
    ax=axes[1,col]
    ax.set_title(label)
    ax.fill_between(X,d[key+'16'],d[key+'84'],color=blue,alpha=.13)
    ax.plot(X,d[key+'50'],'o-',ms=5,color=blue)
ax=axes[1,0]
ax.set_title('Local luminosity-cut retention')
ax.plot(X,d.retained,'o-',ms=5,color=blue)
ax.set_ylim(.68,1)
ax.set_ylabel('Fraction retained')
fig.supxlabel(r'$\log(\mathrm{sSFR}/\mathrm{yr}^{-1})$',fontsize=21,y=.02)
for ext in ['png','pdf']:
    fig.savefig(root/'figure'/f'ssfr_turnover_v3.{ext}',dpi=200)
