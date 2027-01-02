"""Filter archived memberships by DR4 AGN flags only. Never reassign bins."""
from pathlib import Path
import pandas as pd
root=Path(__file__).resolve().parents[2]/'results'
out=root/'legacy_agn_subset'
out.mkdir(exist_ok=True)
audit=pd.read_csv(root/'jades_v3/audit.csv')
flags=['Unique_ID','BL_VETO','XR_VETO','BPT_CLASS','z_DR3']
audit=audit.rename(columns={'NIRSpec_ID':'id'})
summary=[]
for label,stem in [('fixed_mass','z_fixed_mass'),('physical','mass_sfr_ssfr_sigma_sfr_v1')]:
    a=pd.read_csv(root/'csv'/('stacked_sii_ne_vs_'+stem)/'jades_members.csv',float_precision='round_trip')
    a['TIER']=a.spec_file.str.extract(r'nirspec_(.*)-[0-9]+_f')[0]
    cross=pd.read_csv(root/'jades_v3/crosswalk.csv').rename(columns={'NIRSpec_ID':'id'})
    match=a.merge(cross[['id','z_DR3','Unique_ID']],on='id',how='left')
    match=match[abs(match.z-match.z_DR3)<1e-6].drop_duplicates(['parameter','bin_index','id','Unique_ID'])
    b=match.merge(audit[flags[:-1]],on='Unique_ID',how='left',validate='many_to_one')
    assert len(b)==len(a) and b.BPT_CLASS.notna().all()
    assert set(zip(a.parameter,a.bin_index,a.id))==set(zip(b.parameter,b.bin_index,b.id))
    assert b.Unique_ID.notna().all() and (abs(b.z-b.z_DR3)<1e-6).all()
    b['reason']='keep'
    b.loc[b.BPT_CLASS==1,'reason']='Kewley13'
    b.loc[b.XR_VETO,'reason']='Xray'
    b.loc[b.BL_VETO,'reason']='Broad'
    b['keep']=b.reason.eq('keep')
    for (k,i),g in b.groupby(['parameter','bin_index']):
        assert g.id.is_unique
        summary.append([k,i,len(g),*(g.reason.eq(t).sum() for t in ['Broad','Xray','Kewley13','keep']),sum(g.keep&(g.BPT_CLASS==3))])
    print(label,b.loc[~b.keep,'id'].unique() if label=='fixed_mass' else len(b))
    b.to_csv(out/f'{label}_audit.csv',index=False)
    b[b.keep].to_csv(out/f'{label}_members.csv',index=False)
d=pd.DataFrame(summary,columns='parameter bin old Broad Xray Kewley13 retained BPT_unknown_retained'.split())
print(d.to_string(index=False))
d.to_csv(out/'counts.csv',index=False)
