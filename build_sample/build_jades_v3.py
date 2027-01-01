"""Nishigaki DR3 crosswalk to JADES DR4 R1000 5pix and galaxy selection."""
from pathlib import Path
import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.table import Table
from astropy.cosmology import Planck18

root=Path(__file__).resolve().parents[2]
data=root/'data/data_JADES'
dr=data/'JADES_DR4'
out=root/'results/jades_v3'
out.mkdir(exist_ok=True,parents=True)
fig=root/'results/figure'
src=pd.read_csv(data/'JADES_DR3/data_from_Nishigaki/jades_info.csv',float_precision='round_trip')
src['DR3_ROW']=src.index
key=['RA_TARG','Dec_TARG','NIRSpec_ID']
cat=dr/'catalog/Combined_DR4_external_v1.2.1.fits'
obs=fits.getdata(cat,'Obs_info')
s=fits.getdata(cat,'R1000_5pix')
assert np.array_equal(obs['Unique_ID'],s['Unique_ID'])
def frame(t,names):
    return pd.DataFrame({k:t[k].astype(t[k].dtype.newbyteorder('=')) for k in names})
d=frame(obs,key+['Unique_ID','Field','NIRCam_DR5_ID','PID','z_Spec','z_Spec_flag'])
d['DR4_ROW']=d.index
d=d.merge(src,on=key,how='inner',validate='many_to_many')
assert len(d)==len(src)==d.DR3_ROW.nunique() and d.Unique_ID.nunique()==848
d['dz_dr3']=abs(d.z_spec-d.z_Spec)
d=d.rename(columns={'z_spec':'z_DR3'})
d=d.sort_values(['Unique_ID','dz_dr3','DR3_ROW'])
d['DR3_REP']=~d.duplicated('Unique_ID')
d.to_csv(out/'crosswalk.csv',index=False)
d=d[d.DR3_REP].sort_values('DR4_ROW').reset_index(drop=True)
lines=['S2_6718','S2_6732','N2_6584','HBaA_6563','O3_5007','HBaB_4861']
for line in lines:
    for suffix in ['_flux','_flux_err','_filter']:
        k=line+suffix
        if k in s.names:
            d[k]=s[k][d.DR4_ROW.to_numpy()].astype(s[k].dtype.newbyteorder("="))
z=d.z_Spec
d['F6731_cgs']=d.S2_6732_flux*1e-20
d['logL6731']=np.log10(4*np.pi*Planck18.luminosity_distance(z.to_numpy()).to_value('cm')**2*d.F6731_cgs)
paths={}
for p in (dr/'JADES_DR4_full_spectra').glob('*/*x1d.fits'):
    k=(p.name.split('_')[4],p.parent.name[-5:])
    assert k not in paths
    paths[k]=p
def coverage(row):
    tier,num=row.Unique_ID.rsplit('_',1)
    def read(setting):
        path=paths.get((tier+'-'+num.zfill(8),setting[:5].upper()))
        if path is None:
            return np.array([]),np.array([]),np.array([])
        t=fits.getdata(path,'EXTRACT5PIX1D')
        x=t['WAVELENGTH']*1e4/(1+row.z_Spec)
        good=np.isfinite(t['FLUX'])
        valid=good & np.isfinite(t['FLUX_ERR']) & (t['FLUX_ERR']>0)
        return x,x[good],x[valid]
    _,good,v=read(row.S2_6732_filter)
    w=v if row.S2_6718_filter==row.S2_6732_filter else read(row.S2_6718_filter)[2]
    return [np.count_nonzero((x>l)&(x<h)) for x,l,h in
            [(good,6550,6575),(good,6705,6740),(good,6600,6650),(v,6680,6705),(v,6740,6765)]] + [
            np.count_nonzero(abs(w-6718.29)<5),np.count_nonzero(abs(v-6732.68)<5)]
cols=['ha','sii','cont','blue','red','pixels_6718','pixels_6732']
d[cols]=[coverage(row) for row in d.itertuples()]
qc=[('positive_z',np.isfinite(z)&(z>0)),('z_flag_ABC',d.z_Spec_flag.isin(['A','B','C']))]
for line in ['S2_6732','S2_6718']:
    f,e=d[line+'_flux'],d[line+'_flux_err']
    qc.extend([(line+'_finite',np.isfinite(f)),(line+'_valid_err',np.isfinite(e)&(e>0))])
qc.extend([(k,d[k]>=limit) for k,limit in zip(cols,[2,2,3,3,3,2,2])])
d['QC']=np.logical_and.reduce([m for _,m in qc])
old=pd.read_csv(fig/'jades_agn_flags_before_lcut.csv').set_index('Unique_ID',verify_integrity=True)
assert set(d.Unique_ID[d.QC])==set(old.index)
# The pre-existing literature match table covers the entire quality sample.
lit=pd.read_csv(fig/'dr4_agn_matches.csv')
lit=lit[lit.Unique_ID.isin(d.Unique_ID)&lit.method.isin(['Broad','X-ray'])].copy()
lit['veto']=lit.status.eq('reported')
for method,flag in [('Broad','Broad'),('X-ray','Xray')]:
    d[flag]=d.Unique_ID.isin(lit.loc[lit.veto&lit.method.eq(method),'Unique_ID'])
    assert np.array_equal(d.set_index('Unique_ID').loc[old.index,flag],old[method])
# Positive NIRCam IDs are field-specific. Inspect all repeats for redshift consistency.
d['GALAXY_ID']=np.where(d.NIRCam_DR5_ID>0,d.Field+'_'+d.NIRCam_DR5_ID.astype(str),d.Unique_ID)
group=d.groupby('GALAXY_ID')
assert (group.z_Spec.max()-group.z_Spec.min()).max()<.001
d['N_OBS']=group.Unique_ID.transform('size')
d['core_count']=d.pixels_6718+d.pixels_6732
rank=d.sort_values(['QC','z_Spec_flag','core_count','Unique_ID'],ascending=[False,True,False,True])
d['PRIMARY']=d.index.isin(rank.drop_duplicates('GALAXY_ID').index)
d['BL_VETO']=group.Broad.transform('max')
d['XR_VETO']=group.Xray.transform('max')
n,a,o,b=[d[line+'_flux'] for line in lines[2:]]
valid=np.all(np.isfinite([n,a,o,b])&(np.array([n,a,o,b])>0),axis=0)
with np.errstate(invalid='ignore',divide='ignore'):
    x=np.log10(n/a).where(valid)
    y=np.log10(o/b).where(valid)
    limit=.02+.1833*z
    threshold=.61/(x-limit)+1.2+.03*z
d['BPT_X']=x
d['BPT_Y']=y
d['K13_Y']=threshold.where(x<limit)
d['EXTRAPOLATED']=z>3.5
agn=valid&((x>=limit)|(y>=threshold))
d['BPT_CLASS']=np.where(valid,agn.astype(int),3)
assert valid[d.QC].all()
d['BPT_INPUT']=d.QC & d.PRIMARY & ~d.BL_VETO & ~d.XR_VETO
d['LZ_INPUT']=d.BPT_INPUT & ~agn
d['SELECTED']=d.LZ_INPUT & (d.logL6731>39)
obs_selected=d.QC & ~d.Broad & ~d.Xray & ~agn & (d.logL6731>39)
assert set(d.Unique_ID[obs_selected])==set(old.index[old.SF_without_external & (old.logL6731>39)])
assert np.allclose(d.set_index('Unique_ID').loc[old.index,'logL6731'],old.logL6731,rtol=0,atol=1e-10)
def flow(steps,name):
    rows=[('Nishigaki_DR3',len(src),0,len(src)),('DR4_match',len(src),0,len(src)),
          ('unique_DR4_observation',len(src),len(src)-len(d),len(d))]
    live=np.ones(len(d),bool)
    first=np.zeros(len(d),int)
    for label,cond in steps:
        before=live.sum()
        first[live & ~cond]=len(rows)
        live &= cond
        rows.append((label,before,before-live.sum(),live.sum()))
    table=pd.DataFrame(rows,columns=['stage','before','removed','remaining'])
    table.index.name='step'
    table.to_csv(out/(name+'.csv'))
    assert np.array_equal(live,d.SELECTED)
    return first
external=[('Broad',~d.BL_VETO),('Xray',~d.XR_VETO),('Kewley13',~agn)]
lum=[('positive_F6731',d.F6731_cgs>0),('logL_above_39',d.logL6731>39)]
d['FIRST_FAIL']=flow(qc+[('primary',d.PRIMARY)]+external+lum,'quality_first')
flow([('quality_and_primary',d.QC&d.PRIMARY)]+external+lum,'summary')
# Keep the observation-only selection separately for comparisons with old figures.
lit.merge(d[['Unique_ID','GALAXY_ID','PRIMARY','SELECTED']],on='Unique_ID').to_csv(out/'external_matches.csv',index=False)
for name,mask in [('audit',np.ones(len(d),bool)),('selected',d.SELECTED),('selected_observations',obs_selected)]:
    sub=d[mask]
    sub.to_csv(out/(name+'.csv'),index=False)
    table=Table.from_pandas(sub)
    table.meta['COSMO']='Planck18'
    table.meta['DR4VER']='1.2.1'
    for k in table.colnames:
        if k.endswith(('_flux','_flux_err')):
            table[k].unit='1e-20 erg / (s cm2)'
    table['F6731_cgs'].unit='erg / (s cm2)'
    table.write(out/(name+'.fits'),overwrite=True)
print(pd.read_csv(out/'quality_first.csv').to_string(index=False))
print(d[d.N_OBS>1][['Unique_ID','QC','PRIMARY','SELECTED']])
print(d[d.SELECTED][['EXTRAPOLATED','logM','SFR_hb']].count(),d[d.SELECTED].EXTRAPOLATED.sum())
