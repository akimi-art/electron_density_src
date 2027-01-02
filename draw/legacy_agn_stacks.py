"""Old DR3 eligibility, fixed memberships, subtract reported AGN only."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from astropy.io import fits
root=Path(__file__).resolve().parents[2]/'results'
sys.path.insert(0,str(root.parent/'electron_density_src/analysis/SDSS'))
import stacked_sii_ne_vs_mass_sfr_ssfr_sigma_sfr_v1 as old
out=root/'legacy_agn_subset'
read=lambda p:pd.read_csv(p,float_precision='round_trip')
z=read(out/'fixed_mass_members.csv')
phys=read(out/'physical_members.csv')
items={int(it['id']):it for it in old.load_jades()}
assert set(items)==set(int(it['id']) for it in items.values())
cross=read(root/'jades_v3/crosswalk.csv')
audit=read(root/'jades_v3/audit.csv').set_index('Unique_ID')
catalog=read(old.JADES_CSV).drop_duplicates('NIRSpec_ID').set_index('NIRSpec_ID')
groups=[]
for i,g in z.groupby('bin_index'):
    groups.append(('z',i,g.z.min(),g.z.max(),dict(zip(g.id,g.z))))
for (key,i),g in phys[phys.parameter!='sfr'].groupby(['parameter','bin_index']):
    groups.append((key,i,g.bin_lo.iloc[0],g.bin_hi.iloc[0],dict(zip(g.id,g.x))))
checks=[]
for key,ranges in [('sfr',[(.8,1.1),(1.1,1.4)]),('OH',[(8.5,8.7)])]:
    for i,(l,h) in enumerate(ranges,1):
        used={}
        for k,it in items.items():
            x=it['sfr'] if key=='sfr' else catalog.loc[k,'logOH']
            if not l<=x<h: continue
            a=cross[(cross.NIRSpec_ID==k)&(abs(cross.z_DR3-it['z'])<1e-6)].Unique_ID.unique()
            assert len(a)==1,(k,a)
            b=audit.loc[a[0]]
            reason='Broad' if b.BL_VETO else 'Xray' if b.XR_VETO else 'Kewley13' if b.BPT_CLASS==1 else 'keep'
            checks.append([key,i,k,x,a[0],reason,b.BPT_CLASS])
            if reason=='keep': used[k]=x
        groups.append((key,i,l,h,used))
pd.DataFrame(checks,columns='parameter bin id x Unique_ID reason BPT_CLASS'.split()).to_csv(out/'sfr_oh_audit.csv',index=False)
paths={p.name:p for p in (root.parent/'data/data_JADES/JADES_DR4/JADES_DR4_full_spectra').glob('*/*x1d.fits')}
for rel in ['DR3','DR4']:
    dest=out/rel
    dest.mkdir(exist_ok=True)
    old.STACK_DIR=dest
    rng=np.random.default_rng(42)
    rows=[]; records=[]
    for key,i,l,h,used in groups:
        tag=key+str(i)
        batch=[]
        for k,x in used.items():
            it=items[k].copy()
            if rel=='DR4':
                name=Path(it['spec_file']).name.replace('mediumjwst1180','mediumjwst')
                path=paths[name]
                t=fits.getdata(path,'EXTRACT5PIX1D')
                w=t['WAVELENGTH'].astype(float)*1e4/(1+it['z'])
                f=t['FLUX'].astype(float)
                e=t['FLUX_ERR'].astype(float)
                bad=(f<np.nanmedian(f)-5*np.nanstd(f))|~np.isfinite(e)|(e<=0)
                f[bad]=e[bad]=np.nan
                it['flux'],it['err']=[interp1d(w,v,bounds_error=False)(old.WAVE_GRID) for v in (f,e)]
                it['spec_file']=str(path)
            assert np.isfinite(it['flux'][(old.WAVE_GRID>6710)&(old.WAVE_GRID<6740)]).any(),k
            records.append([tag,k,x,it['z'],it['spec_file']])
            it[tag]=it['z']
            batch.append(it)
        r=old.stack_highz(batch,tag,dict(highz_bins=[(.5,8)]),500,rng)[0][0]
        assert r['N']==len(used)
        r.update(parameter=key,bin_index=i,bin_lo=l,bin_hi=h,left=l,right=h,x=np.median(list(used.values())))
        for col in ['ne','ne_lo','ne_hi']: r['log_'+col]=np.log10(r[col])
        rows.append(r)
        print(rel,tag,len(batch),r['status'],r['ne'],flush=True)
        pd.DataFrame(rows).to_csv(dest/'high.csv',index=False)
    pd.DataFrame(records,columns='bin id x z file'.split()).to_csv(dest/'members.csv',index=False)
    local=read(root/'sii_stacks_v3/fixed_mass_z/density_results.csv').iloc[:1]
    pd.concat([local,pd.DataFrame(rows[:2])]).to_csv(dest/'density_results.csv',index=False)
