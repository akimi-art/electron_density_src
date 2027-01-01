"""Rebuild the DR7 selection from the master. One row per spectrum in audit."""
from pathlib import Path
import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.table import Table
from astropy.coordinates import SkyCoord
from astropy.cosmology import Planck18
from scipy.optimize import brentq

root=Path(__file__).resolve().parents[2]
res=root/'results'
out=res/'sdss_v3'
out.mkdir(exist_ok=True)
ext=root/'data/data_SDSS/DR7/fits_files'
sky=res/'sdss_sky'
keys=['PLATEID','MJD','FIBERID']
t=fits.getdata(res/'fits/mpajhu_dr7_v5_2_master.fits',1)
n=len(t)
assert n==927552 and np.array_equal(t['ROW_ID'],np.arange(n))
index=pd.MultiIndex.from_arrays([t[k].astype(int) for k in keys],names=keys)
assert index.is_unique
gal=t['GALAXY_ID'].astype(int)
z=t['Z'].astype(float)
valid=t['COORD_Z_VALID']
primary=t['IS_PRIMARY']
assert len(np.unique(gal[primary]))==primary.sum()

def masks(prefix):
    return pd.read_csv(sky/(prefix+'dtn26_sdss_sii_plate_masks.csv.gz')).set_index(keys,verify_integrity=True)
full=masks('all_dr7_')
assert len(full)==n and index.isin(full.index).all()
full=full.reindex(index)
old=masks('')
prev=full.loc[old.index]
assert (prev[['status','AND_pixels','OR_pixels']].fillna('-')==old[['status','AND_pixels','OR_pixels']].fillna('-')).all().all()
assert np.allclose(prev.z,old.z,rtol=0,atol=1e-10)
assert np.allclose(full.z[valid],z[valid],rtol=0,atol=1e-10)
print('Checked masks',n,len(old),flush=True)
has=full.status.eq('ok').to_numpy()
mismatch=full.detail.str.startswith('Plate/MJD',na=False).to_numpy()
assert np.array_equal(~has,mismatch|full.detail.eq('Incomplete wavelength coverage').to_numpy())
bits=np.full((n,2),-1,dtype=np.int32)
for j in range(2):
    bits[has,j]=full.AND_pixels[has].str.split(';').str[1+3*j].astype(int)
clear=(bits==0).all(axis=1)
del full,old,prev
ii=np.flatnonzero(valid)
coords=SkyCoord(t['RA'][ii],t['DEC'][ii],unit='deg')
classes=['BALQSO','QSO_BAL','QSO','BLAGN','NLAGN','BLAZAR','BLLAC']
matches=[]
def match(tag,file,fields,xy,zfield):
    a=fits.getdata(ext/file,1)
    pmf=pd.MultiIndex.from_arrays([a[k].astype(int) for k in fields])
    idx=index.get_indexer(pmf)
    exact=idx>=0
    ra,dec=[a[k].astype(float) for k in xy]
    red=a[zfield].astype(float)
    opt=np.isfinite(ra+dec)&(np.abs(dec)<=90)&(ra>=0)&(ra<360)
    src=np.flatnonzero(opt)
    sc=SkyCoord(ra[opt],dec[opt],unit='deg')
    nearest,sep,_=sc.match_to_catalog_sky(coords)
    dist=np.full(len(a),np.nan)
    dist[src]=sep.arcsec
    new=(~exact[src])&(sep.arcsec<=1)&(np.abs(red[src]-z[ii[nearest]])<.001)
    idx[src[new]]=ii[nearest[new]]
    used=np.flatnonzero(idx>=0)
    if tag=='Liu':
        cls=np.full(len(a),'BLAGN')
        conf=np.full(len(a),-1)
        accept=np.ones(len(a),bool)
    else:
        cls=np.char.strip(a['ClassBest'].astype(str))
        conf=a['ConfBest'].astype(int)
        accept=np.isin(cls,classes)&(conf==3)
    df=pd.DataFrame(dict(source=tag,source_row=used,match=np.where(exact[used],'PMF','sky_z'),
        matched_row=idx[used],GALAXY_ID=gal[idx[used]],nearest_arcsec=dist[used],external_z=red[used],
        dr7_z=z[idx[used]],classification=cls[used],confidence=conf[used],veto=accept[used]))
    matches.append(df)
    print(tag,len(used),df.groupby(['match','veto']).size().to_dict(),flush=True)
    return np.isin(gal,df.loc[df.veto,'GALAXY_ID'])
liu=match('Liu','Liu2019_SDSS_DR7_BroadLine_AGN.fits',['Plate','MJD','Fiber'],['RAJ2000','DEJ2000'],'z')
rx,xm=[match(k,'Comparat2020_SPIDERS_'+k+'_DR16.fits',['PlateBest','MJDBest','FiberBest'],['RASdeg','DESdeg'],'zBest') for k in ['2RXS','XMMSL2']]
m=pd.concat(matches,ignore_index=True)
m.to_csv(out/'external_matches.csv',index=False)
a,b,c,d=[t[k+'_FLUX'].astype(float) for k in ('NII_6584','H_ALPHA','OIII_5007','H_BETA')]
with np.errstate(divide='ignore',invalid='ignore'):
    x=np.log10(a/b)
    y=np.log10(c/d)
    placed=(a>0)&(b>0)&(c>0)&(d>0)&np.isfinite(x)&np.isfinite(y)
    agn=placed&((x>=.05)|(y>=.61/(x-.05)+1.3))
bpt=np.where(placed,agn.astype(int),3).astype('i2')
assert np.array_equal(~agn,fits.getdata(res/'fits/mpajhu_dr7_v5_2_master_v2_Ka03_Reu.fits',1)['NOT_AGN_V2'])
def factor(v):
    return 4*np.pi*Planck18.luminosity_distance(v).to_value('cm')**2
zmax=brentq(lambda v: factor(v)*1e-17-1e39,.001,.4)
f=t['SII_6731_FLUX'].astype(float)
lum=np.full(n,np.nan)
use=primary&valid&np.isfinite(f)&(f>0)
lum[use]=np.log10(factor(z[use])*f[use]*1e-17)
quality=[('valid_coordinates_z',valid),('primary',primary),('z_warning_zero',t['Z_WARNING']==0),
         ('finite_positive_zerr',np.isfinite(t['Z_ERR'])&(t['Z_ERR']>0))]
for line in ['SII_6717','SII_6731']:
    err=t[line+'_FLUX_ERR']
    quality.extend([(line+'_finite',np.isfinite(t[line+'_FLUX'])),(line+'_err',np.isfinite(err)&(err>0))])
quality.extend([(k,t[k]) for k in ('MASS_OK','SFR_OK','RE_SANE_u')])
skytests=[('plate_mjd_consistent',~mismatch),('coverage',has),('AND_both_centers',clear)]
external=[('Liu19',~liu),('Comparat20_2RXS',~rx),('Comparat20_XMMSL2',~xm)]
bpttest=[('Kauffmann03',~agn)]
limits=[('positive_F6731',f>0),('logL_below_43',lum<43),('logL_above_39',lum>39),('z_below_'+str(zmax),z<zmax)]
def combine(steps):
    return np.logical_and.reduce([test for name,test in steps])
def flow(steps,name):
    live=np.ones(n,bool)
    rows=[('input',n,0,n)]
    first=np.zeros(n,'i2')
    for i,(label,test) in enumerate(steps,1):
        before=live.sum()
        first[live&~test]=i
        live &= test
        rows.append((label,before,before-live.sum(),live.sum()))
    tab=pd.DataFrame(rows,columns=['stage','before','removed','remaining'])
    tab.index.name='step'
    tab.to_csv(out/(name+'.csv'))
    print(name,tab.to_string(),flush=True)
    return live,first
final,first=flow(quality+skytests+external+bpttest+limits,'quality_first')
check,other=flow(quality+external+bpttest+skytests+limits,'processing_order')
assert np.array_equal(final,check)
q=combine(quality+skytests)
pre=q&~liu&~rx&~xm
parent=pre&~agn
assert np.array_equal(final,parent&(lum>39)&(lum<43)&(z<zmax))
flow([('quality',q),external[0],('Comparat20',~(rx|xm)),bpttest[0],('luminosity',combine(limits[:-1])),limits[-1]],'summary')
print('BPT counts',np.bincount(bpt[pre]),np.bincount(bpt[final]))
print('Out of plot',sum(final&(lum>42)), 'previous selected',sum(q&~agn&(lum>39)&(lum<=42)&(z<zmax)))
m['quality']=m.GALAXY_ID.isin(gal[q])
m['final']=m.GALAXY_ID.isin(gal[final])
m.to_csv(out/'external_matches.csv',index=False)
audit=Table({k:t[k] for k in ['ROW_ID','GALAXY_ID']+keys+['Z']})
for k,v in dict(QC_BASE=combine(quality),MASK_VALID=has,PMF_MISMATCH=mismatch,AND6717=bits[:,0],AND6731=bits[:,1],
                QC=q,LIU19=liu,RXS=rx,XMMSL2=xm,BPT_CLASS=bpt,BPT_INPUT=pre,
                BPT_X=np.where(placed,x,np.nan),BPT_Y=np.where(placed,y,np.nan),LZ_INPUT=parent,
                LOG_L6731=lum,FIRST_FAIL=first,PROCESS_FAIL=other,SELECTED=final).items():
    audit[k]=v
audit.meta['ZMAX']=zmax
audit.meta['COSMO']='Planck18'
audit.write(out/'audit.fits',overwrite=True)
sample=Table(t[final])
for k in audit.colnames:
    if k not in sample.colnames: sample[k]=audit[k][final]
sample.meta.update(audit.meta)
sample.write(out/'selected.fits',overwrite=True)
