"""Fixed DR3 legacy selection minus AGN, SFR bins 0.2 dex."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parents[2]/'results'
sys.path.insert(0,str(root.parent/'electron_density_src/analysis/SDSS'))
import stacked_sii_ne_vs_mass_sfr_ssfr_sigma_sfr_v1 as old
base=root/'legacy_agn_subset/DR3'
out=base/'sfr_grid'
out.mkdir(exist_ok=True)
old.STACK_DIR=out
if '--plot-only' not in sys.argv:
    items=old.load_jades()
    cross=pd.read_csv(root/'jades_v3/crosswalk.csv')
    audit=pd.read_csv(root/'jades_v3/audit.csv').set_index('Unique_ID')
    selected=[]
    records=[]
    for it in items:
        k=int(it['id'])
        if not -1<=it['sfr']<1.6: continue
        a=cross[(cross.NIRSpec_ID==k)&(abs(cross.z_DR3-it['z'])<1e-6)].Unique_ID.unique()
        assert len(a)==1,(k,a)
        b=audit.loc[a[0]]
        reason='Broad' if b.BL_VETO else 'Xray' if b.XR_VETO else 'Kewley13' if b.BPT_CLASS==1 else 'keep'
        records.append([k,a[0],it['sfr'],it['z'],reason,b.BPT_CLASS])
        if reason=='keep': selected.append(it)
    rec=pd.DataFrame(records,columns='id Unique_ID sfr z reason BPT_CLASS'.split())
    rec.to_csv(out/'audit.csv',index=False)
    keep=rec.query("reason=='keep'")
    print(len(keep),keep.BPT_CLASS.value_counts())
    orig=pd.read_csv(base/'members.csv')
    for i,(l,h) in enumerate([(.8,1.1),(1.1,1.4)],1):
        assert set(keep.id[(keep.sfr>=l)&(keep.sfr<h)])==set(orig.id[orig.bin=='sfr'+str(i)])
    rows,mem=old.stack_highz(selected,'sfr',dict(highz_bins=[(i/5,(i+1)/5) for i in range(-5,8)]),500,np.random.default_rng(42))
    assert len(mem)==len(selected)
    pd.DataFrame(mem).to_csv(out/'members.csv',index=False)
    df=pd.DataFrame(rows)
    for k in ['ne','ne_lo','ne_hi']: df['log_'+k]=np.log10(df[k])
    df.to_csv(out/'summary.csv',index=False)
df=pd.read_csv(out/'summary.csv')
print(df[['bin_lo','N','status','log_ne','log_ne_lo','log_ne_hi']].round(3).to_string(index=False))
prev=pd.read_csv(base/'high.csv').query("parameter=='sfr'")
plt.rcParams.update({'font.family':'STIXGeneral','mathtext.fontset':'stix','font.size':18,'axes.linewidth':1.5})
fig,(ax,n)=plt.subplots(2,1,sharex=True,figsize=(10,7),height_ratios=[4,1],layout='constrained')
n.bar(df.bin_lo+.1,df.N,width=.188,color='#afbfca')
for r in df.itertuples():
    n.text(r.bin_lo+.1,r.N+1,str(r.N),ha='center',fontsize=13)
    if not np.isfinite(r.log_ne):
        ax.axvspan(r.bin_lo,r.bin_hi,color='.92',zorder=-2)
    elif not np.isfinite(r.log_ne_lo):
        ax.annotate('',(r.x,1.38),(r.x,r.log_ne),arrowprops=dict(arrowstyle='->',color='#bd193b',lw=1.4,ls='--'))
for t,c,m,label in [(prev,'#34658a','o','Adopted bins'),(df[df.log_ne.notna()],'#bd193b','*','0.2 dex')]:
    y=t.log_ne
    ax.errorbar(t.x,y,xerr=[t.x-t.bin_lo,t.bin_hi-t.x],yerr=[y-t.log_ne_lo.fillna(y),t.log_ne_hi-y],fmt=m,color=c,ms=15 if m=='*' else 8,capsize=4,label=label)
ax.set(ylabel=r'$\log(n_{\rm e}/\mathrm{cm}^{-3})$',ylim=(1.28,3.94),xlim=(-1.04,1.64))
ax.legend(loc='upper right',frameon=False,fontsize=16)
n.set(ylim=(0,83),xticks=np.arange(-5,9)/5,ylabel='N',xlabel=r'$\log(\mathrm{SFR}/[M_\odot\,\mathrm{yr}^{-1}])$')
for a in (ax,n):
    a.minorticks_on()
    a.tick_params(which='both',direction='in',top=True,right=True)
for ext in ('png','pdf'): fig.savefig(out/f'comparison.{ext}',dpi=180)
