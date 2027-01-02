"""Fixed v3 membership. Apply legacy spectral analysis only."""
from pathlib import Path
import sys
import matplotlib
matplotlib.use('Agg')
import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from physical_samples_v3 import root,j,high,fits
sys.path.insert(0,str(root.parent/'electron_density_src/analysis/SDSS'))
import stacked_sii_ne_vs_mass_sfr_ssfr_sigma_sfr_v1 as old
src=root/'sii_stacks_v3'
release=sys.argv[1]
assert release in ['DR3','DR4']
out=src/('current_legacy_'+release)
five='--sfr-five' in sys.argv
wide='--sfr-wide' in sys.argv
split='--sfr-split' in sys.argv
if split: out=out/'sfr_split'
elif wide: out=out/'sfr_wide'
elif five: out=out/'sfr_five'
out.mkdir(exist_ok=True,parents=True)
old.STACK_DIR=out
d=pd.read_csv(src/'manual_bins_mc.csv')
zdata=pd.read_csv(src/'fixed_mass_z/density_results.csv')
names=pd.read_csv(src/'dr4_inputs.csv').set_index('id').file
paths={p.name:p for p in (root.parent/f'data/data_JADES/JADES_{release}/JADES_{release}_full_spectra').glob('*/*x1d.fits')}
ids=j['Unique_ID'].astype(str)
cache={}
rng=np.random.default_rng(42)
records=[]
def spectrum(k):
    a=j[k]
    name=names[ids[k]]
    if release=='DR3':
        name='hlsp_jades_jwst_nirspec_'+a['TIER']+'-%08d_'%a['NIRSpec_ID']+'_'.join(name.split('_')[5:])
    p=paths.get(name)
    if not p: return None
    z=float(a['z_DR3' if release=='DR3' else 'z_Spec'])
    t=fits.getdata(p,'EXTRACT1D' if release=='DR3' else 'EXTRACT5PIX1D')
    w=t['WAVELENGTH'].astype(float)*1e4/(1+z)
    f=t['FLUX'].astype(float)
    e=t['FLUX_ERR'].astype(float)
    bad=(f<np.nanmedian(f)-5*np.nanstd(f))|~np.isfinite(e)|(e<=0)
    f[bad]=e[bad]=np.nan
    fi,ei=[interp1d(w,v,bounds_error=False)(old.WAVE_GRID) for v in (f,e)]
    if not np.isfinite(fi[(old.WAVE_GRID>6710)&(old.WAVE_GRID<6740)]).any(): return None
    return dict(id=ids[k],z=z,flux=fi,err=ei,spec_file=str(p),grating=p.parent.name[-5:])
def run(key,m,n):
    assert m.sum()==n
    items=[]
    for k in np.flatnonzero(m):
        if k not in cache: cache[k]=spectrum(k)
        it=cache[k]
        records.append([key,ids[k],it['spec_file'] if it else 'missing'])
        if it: items.append(dict(it,**{key:it['z']}))
    pd.DataFrame(records,columns=['bin','id','file']).to_csv(out/'inputs.csv',index=False)
    if len(items)!=n: print(key,len(items),n,flush=True); return
    r=old.stack_highz(items,key,dict(highz_bins=[(.5,8)]),500,rng)[0][0]
    assert r['N']==n
    return dict(R=r['R'],R16=r['R_p16'],R84=r['R_p84'],ne=r['ne'],ne_lo=r['ne_lo'],ne_hi=r['ne_hi'],status=r['status'],nfit=round(r['mc_success_fraction']*500),n_in_grid=round(r['physical_ratio_fraction']*500))
if split:
    import matplotlib.pyplot as plt
    v=high[1]
    rows=[]
    for a,b in [(8,11),(11,14),(11,15)]:
        m=(v>=a/10)&(v<b/10)
        r=run(f'sfr_{a}_{b}',m,m.sum())
        assert r and r['status']=='ok' and len(set(ids[m]))==m.sum()
        rows.append(dict(left=a/10,right=b/10,N=m.sum(),x=np.median(v[m]),
                         median_z=np.median(j['z_Spec'][m]),**r))
    tab=pd.DataFrame(rows)
    tab['log_ne']=np.log10(tab['ne'])
    print(tab.to_string(index=False))
    tab.to_csv(out/'summary.csv',index=False)
    fine=pd.read_csv(out.parent/'sfr_wide/summary.csv')
    fine=fine[(fine.left>=.8)&(fine.right<=1.4)]
    assert sum(fine.N)==sum(tab.N[:2])
    plt.rcParams.update({'font.family':'STIXGeneral','mathtext.fontset':'stix','font.size':18,'axes.linewidth':1.5})
    fig,axes=plt.subplots(1,2,sharey=True,figsize=(10,4.8),layout='constrained')
    for i,ax in enumerate(axes,1):
        for t,c,marker,label in [(fine,'#75899a','o','0.2 dex'),(tab.iloc[[0,i]],'#bd193b','*','2 bins')]:
            y=t.log_ne
            ax.errorbar(t.x,y,xerr=[t.x-t.left,t.right-t.x],yerr=[y-np.log10(t.ne_lo),np.log10(t.ne_hi)-y],
                        fmt=marker,ms=15 if marker=='*' else 7,color=c,capsize=4,label=label)
        ax.set(xlim=(.77,1.53),xticks=[.8,1,1.2,1.4],title=rf'$0.8\leq\log\,\mathrm{{SFR}}<{tab.right[i]}$')
        ax.minorticks_on()
        ax.tick_params(which='both',direction='in',top=True,right=True)
    axes[0].set_ylabel(r'$\log(n_{\rm e}/\mathrm{cm}^{-3})$')
    axes[0].legend(loc='lower left',fontsize=14,frameon=False,ncol=2)
    axes[0].set_ylim(axes[0].get_ylim()[0]-.09,axes[0].get_ylim()[1]+.02)
    fig.supxlabel(r'$\log(\mathrm{SFR}/[M_\odot\,\mathrm{yr}^{-1}])$')
    for ext in ['png','pdf']: fig.savefig(out/f'comparison.{ext}',dpi=180)
    sys.exit()
if five or wide:
    import matplotlib.pyplot as plt
    v=high[1]
    rows=[]
    for i in ([*range(5),*range(-5,0),*range(5,8)] if wide else range(5)):
        l,h=i/5,(i+1)/5
        m=(v>=l)&(v<h) if wide else (v>=l)&(v<h)&(v>0)
        r=run(f'sfr_{i+1}',m,m.sum())
        assert r
        rows.append(dict(left=l,right=h,N=m.sum(),x=np.median(v[m]),median_z=np.median(j['z_Spec'][m]),**r))
    tab=pd.DataFrame(rows).sort_values("left")
    tab['log_ne']=np.log10(tab['ne'])
    print(tab.to_string(index=False))
    tab.to_csv(out/'summary.csv',index=False)
    prior=pd.read_csv(out.parent/'inputs.csv')
    orig=prior[prior.bin.str.startswith('sfr')]
    assert sorted((i,f) for key,i,f in records if key in {f'sfr_{k}' for k in range(1,6)})==sorted(zip(orig.id,orig.file))
    prev=pd.read_csv(out.parent/'manual_bins_mc.csv').query("sample=='high_z' and parameter=='sfr'")
    plt.rcParams.update({'font.family':'STIXGeneral','mathtext.fontset':'stix','font.size':18,'axes.linewidth':1.5})
    fig,ax=plt.subplots(figsize=(10 if wide else 7,5.3),layout='constrained')
    if wide:
        plt.close(fig)
        fig,(ax,counts)=plt.subplots(2,1,figsize=(10,7),sharex=True,height_ratios=[4,1],layout='constrained')
        counts.bar(tab.left+.1,tab.N,width=.19,color='#b7c4cf')
        for r in tab.itertuples():
            counts.text(r.left+.1,r.N+2,str(r.N),ha='center',fontsize=13)
            if r.status!='ok':
                ax.axvspan(r.left,r.right,color='.93',zorder=-2)
        counts.set(ylim=(0,120),ylabel='N',xticks=np.arange(-5,9)/5)
        counts.tick_params(direction='in',top=True,right=True)
        tab=tab[tab.status=='ok']
    for t,c,marker,label in [(prev,'#607d95','o','2 bins'),(tab,'#bd193b','*','0.2 dex' if wide else '5 bins')]:
        y=np.log10(t['ne'])
        ax.errorbar(t.x,y,xerr=[t.x-t.left,t.right-t.x],yerr=[y-np.log10(t.ne_lo),np.log10(t.ne_hi)-y],
                    fmt=marker,ms=15 if marker=='*' else 8,color=c,capsize=4,label=label)
    ax.set(xlim=(-1.04,1.64) if wide else (-.03,1.03),xlabel=r'$\log(\mathrm{SFR}/[M_\odot\,\mathrm{yr}^{-1}])$',ylabel=r'$\log(n_{\rm e}/\mathrm{cm}^{-3})$')
    if wide:
        counts.set_xlabel(ax.get_xlabel())
        ax.set_xlabel('')
    ax.margins(y=.22)
    ax.minorticks_on()
    ax.tick_params(which='both',direction='in',top=True,right=True)
    ax.legend(loc='best',frameon=False,fontsize=15)
    for ext in ('png','pdf'): fig.savefig(out/f'comparison.{ext}',dpi=180)
    sys.exit()
for i,t in zdata.iloc[1:].iterrows():
    r=run('z'+str(i),np.isin(ids,pd.read_csv(src/f'fixed_mass_z/members_{i}.csv').id),t.N)
    if r:
        for c in ['ne','ne_lo','ne_hi']: r['log_'+c]=np.log10(r[c])
        zdata.loc[i,list(r)]=list(r.values())
zdata['n_mc']=[1000,500,500]
for i,t in d[d['sample']=='high_z'].iterrows():
    v=high[['mass','sfr','ssfr','sigma','OH'].index(t.parameter)]
    r=run(t.parameter+str(i),(v>=t.left)&(v<t.right),t.N)
    if r:
        r.update(n_mc=500,bootstrap_dex=np.nan,mc_dex=np.log10(r['ne_hi']/r['ne_lo'])/2)
        d.loc[i,list(r)]=list(r.values())
assert all(cache.values())
zdata.to_csv(out/'density_results.csv',index=False)
d.to_csv(out/'manual_bins_mc.csv',index=False)
