"""Cross-check mass and redshift partitions from original DR4 files."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from astropy.io import fits
root=Path(__file__).resolve().parents[2]/'results'
sys.path.insert(0,str(root.parent/'electron_density_src/analysis/SDSS'))
import stacked_sii_ne_vs_mass_sfr_ssfr_sigma_sfr_v1 as old
out=root/'sii_stacks_v3/current_legacy_DR4'
a=pd.read_csv(out/'inputs.csv')
a=a[a.bin.isin(['mass8','mass9','z1','z2'])]
assert a.groupby('id').file.nunique().max()==1
sel=fits.getdata(root/'jades_v3/selected.fits')
d=pd.DataFrame(dict(id=sel['Unique_ID'].astype(str),m=sel['logM'].astype(float),z=sel['z_Spec'].astype(float)))
d=d[(d.m>=9.4)&(d.m<10)].merge(a.drop_duplicates('id')[['id','file']],validate='one_to_one',how='left')
assert len(d)==54 and d.file.notna().all()
F=[]; E=[]
for row in d.itertuples():
    t=fits.getdata(row.file,'EXTRACT5PIX1D')
    w=t['WAVELENGTH'].astype(float)*1e4/(1+row.z)
    f=t['FLUX'].astype(float); e=t['FLUX_ERR'].astype(float)
    bad=(f<np.nanmedian(f)-5*np.nanstd(f))|~np.isfinite(e)|(e<=0)
    f[bad]=e[bad]=np.nan
    F.append(interp1d(w,f,bounds_error=False)(old.WAVE_GRID))
    E.append(interp1d(w,e,bounds_error=False)(old.WAVE_GRID))
F,E=np.array(F),np.array(E)
ok=np.isfinite(F)&np.isfinite(E)&(E>0)
def measure(m):
    n=ok[m].sum(0)
    y=np.where(ok[m],F[m],0).sum(0)/np.maximum(n,1)
    err=np.sqrt(np.where(ok[m],E[m]**2,0).sum(0))/np.maximum(n,1)
    p=old.fit_sii(y,err)
    r=p[0]/p[1]
    return r,np.log10(old.ne_from_ratio(r)),y,err
lo=d.m<9.65
cut=(d.m>=9.5)&(d.m<9.9)
z=d.z<3
rows=[]
for key,m in [('mass8',lo),('mass9',~lo),('z1',cut&z),('z2',cut&~z),('all',cut),('low',cut&lo),('high',cut&~lo),('below',d.m<9.5),('above',d.m>=9.9),('low_z1',cut&lo&z),('low_z2',cut&lo&~z),('high_z1',cut&~lo&z),('high_z2',cut&~lo&~z)]:
    r,l,y,e=measure(m)
    if key in set(a.bin):
        assert set(d.id[m])==set(a.id[a.bin==key])
        t=fits.getdata(out/(key+'_manual_bin1.fits'))
        for col,v in [('FLUX',y),('FLUX_ERR',e)]:
            u=np.isfinite(t[col])
            np.testing.assert_allclose(t[col][u],v[u],rtol=1e-6,atol=1e-30)
    drops=[(measure(m&(d.id!=i))[1],i) for i in d.id[m]]
    b,i=max((v for v in drops if np.isfinite(v[0])),key=lambda v:abs(v[0]-l))
    rows.append([key,m.sum(),r,l,i,b])
tab=pd.DataFrame(rows,columns='bin N ratio logne largest_influence logne_without'.split())
print(tab.to_string(index=False))
tab.to_csv(out/'mass_z_audit.csv',index=False)
