"""Re-stack v3 galaxies using the previous comparison bins."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator,AutoMinorLocator
from physical_samples_v3 import root,panels,s,j,local,high,fits
from sii_fit_v3 import fit,ratio,logn
sys.path.insert(0,str(root.parent/'electron_density_src/analysis/SDSS'))
import stacked_sii_ne_vs_mass_sfr_ssfr_sigma_sfr_v1 as old

out=root/'sii_stacks_v3'
cfg={**old.PANELS,'OH':dict(xlim=(8.5,9.3),highz_bins=[(8.5,8.7)])}
rng=np.random.default_rng(6731)
def compute():
    keep=np.isin(s['ROW_ID'],fits.getdata(out/'dr7_stack_input.fits')['ROW_ID'])
    rows=[]
    for i,(key,settings) in enumerate(cfg.items()):
        name=panels[i][0]
        lo,hi=settings['xlim']
        step=10 if key=='OH' else 5
        edges=np.arange(np.floor(lo*step),np.ceil(hi*step)+1)/step
        cache={}
        for path in out.glob(name+'_*.npz'):
            with np.load(path) as f:
                wave=f['wave']
                cache.update(zip(f['ids'],f['flux']))
        for tag,x,intervals in [('local',local[i],zip(edges,edges[1:])),('high_z',high[i],settings['highz_bins'])]:
            for l,h in intervals:
                m=(x>=l)&(x<h)
                if tag=='local':
                    m &= keep
                    if m.sum()<old.NMIN: continue
                    a,b=[s[k][m].astype(float) for k in ('SII_6717_FLUX','SII_6731_FLUX')]
                    val=a.sum()/b.sum()
                    draws=[]
                    for _ in range(20):
                        ix=rng.integers(len(a),size=(25,len(a)))
                        draws.extend(a[ix].sum(1)/b[ix].sum(1))
                    z=s['Z'][m]
                else:
                    ids=j['Unique_ID'][m]
                    flux=np.stack([cache[k] for k in ids])
                    val=fit(wave,np.nanmean(flux,axis=0))[0]
                    draws=[fit(wave,np.nanmean(flux[rng.integers(len(ids),size=len(ids))],axis=0))[0] for _ in range(500)]
                    z=j['z_Spec'][m]
                    print(key,l,h,len(ids),val,flush=True)
                rows.append([key,tag,l,h,m.sum(),np.median(x[m]),np.median(z),val,*np.nanpercentile(draws,[16,84]),np.isfinite(draws).sum()])
    d=pd.DataFrame(rows,columns='parameter sample left right N x median_z R R16 R84 nfit'.split())
    for col,r in [('ne','R'),('ne_lo','R84'),('ne_hi','R16')]:
        d[col]=10**np.interp(d[r],ratio[::-1],logn[::-1],left=np.nan,right=np.nan)
    d['status']=np.where(d[['ne','ne_lo','ne_hi']].notna().all(axis=1),'ok','unconstrained')
    d.to_csv(out/'manual_bins.csv',index=False)

# The bootstrap file remains the baseline for the MC comparison.
# --plot-only reads existing results, --refit reruns all five MCMC fits.
import subprocess
def run_step(name):
    subprocess.run([sys.executable,str(Path(__file__).with_name(name))],check=True)

if not set(sys.argv[1:]) & {'--plot-only','--mc-errors','--refit','--refit-ssfr','--refit-breaks'}:
    compute()
    run_step('ne_mc_v3.py')
if '--plot-only' not in sys.argv:
    run_step('ne_regression_v3.py')
d=pd.read_csv(out/'manual_bins_mc.csv')
bands=np.load(out/'manual_bands_mcmc.npz')
trends=pd.read_csv(out/'manual_trends_mcmc.csv').set_index('parameter')
assert set(cfg)==set(bands)==set(trends.index)
plt.rcParams.update({'font.family':'STIXGeneral','mathtext.fontset':'stix','font.size':21,'axes.labelsize':23,'axes.linewidth':1.5})
fig=plt.figure(figsize=(15,9.4))
grid=fig.add_gridspec(2,3,left=.087,right=.985,top=.97,bottom=.113,wspace=0,hspace=.37)
axes=[fig.add_subplot(grid[r,c]) for r,c in [(0,0),(0,1),(1,0),(1,1),(1,2)]]
legend_ax=fig.add_subplot(grid[0,2])
legend_ax.set_axis_off()
for i,(key,cfg_i) in enumerate(cfg.items()):
    ax=axes[i]
    if key in bands:
        xx,a,b,c=bands[key]
        l,h=trends.loc[key,['x_min','x_max']].astype(float)
        left,right=cfg_i['xlim']
        assert xx.min()<=left and xx.max()>=right
        for start,end,style,alpha in [(left,l,'--',.75),(l,h,'solid',1),(h,right,'--',.75)]:
            if end<=start:
                continue
            grid_x=np.r_[start,xx[(xx>start)&(xx<end)],end]
            low,mid,high_band=[np.interp(grid_x,xx,v) for v in (a,b,c)]
            ax.plot(grid_x,mid,ls=style,color='#568bb7',alpha=alpha,lw=1.8)
            ax.fill_between(grid_x,low,high_band,color='#568bb7',alpha=.18*alpha)
    for tag,marker,color,size,label in [('local','o','black',6,r'$z\sim 0$'),('high_z','*','#c02040',16,r'$z\sim 1$–$7$')]:
        sub=d[(d.parameter==key)&(d['sample']==tag)&(d.status=='ok')]
        y=np.log10(sub['ne'])
        ax.errorbar(sub.x,y,xerr=np.array([sub.x-sub.left,sub.right-sub.x]),
                    yerr=np.array([y-np.log10(sub.ne_lo),np.log10(sub.ne_hi)-y]),
                    fmt=marker,color=color,ms=size,capsize=4,lw=1.5,label=label)
    ax.set(xlim=cfg_i['xlim'],ylim=(1.25,3.0),xlabel=panels[i][-1])
    ax.xaxis.set_major_locator(MaxNLocator(4,prune='both'))
    if key=='sfr': ax.set_xticks([-.5,0,.5,1])
    if key=='OH': ax.set_xticks([8.6,8.8,9.0,9.2])
    ax.set_yticks([1.5,2,2.5,3])
    ax.xaxis.set_minor_locator(AutoMinorLocator())
    ax.yaxis.set_minor_locator(AutoMinorLocator())
    ax.tick_params(which='both',direction='in',top=True,right=True,labelleft=i in (0,2))
    ax.tick_params(which='major',length=7,width=1.4)
    ax.tick_params(which='minor',length=3.5,width=1)
fig.supylabel(r'$\log(n_{\rm e}/\mathrm{cm}^{-3})$',x=.011,y=.54,fontsize=28)
legend_ax.legend(*axes[0].get_legend_handles_labels(),loc='center',frameon=False,fontsize=25,labelspacing=.9,markerscale=1.2)
stem='ne_manual_v3_mcmc'
for ext in ('pdf','png'):
    fig.savefig(root/'figure'/f'{stem}.{ext}',dpi=200)
