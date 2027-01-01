"""Per-property normalized distributions of the two final v3 samples."""
from pathlib import Path
import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.cosmology import Planck18
root=Path(__file__).resolve().parents[2]/'results'
out=root/'figure'
s=fits.getdata(root/'sdss_v3/selected.fits')
j=fits.getdata(root/'jades_v3/selected.fits')
t=fits.getdata(root/'JADES/JADES_DR3/master/jades_dr3_mr_step3_shibuya.fits')
def key(a):
    return pd.MultiIndex.from_arrays([a['TIER'].astype(str),a['NIRSpec_ID'].astype(int)])
idx=key(t).get_indexer(key(j))
assert (idx>=0).all()
for col in ('RA_TARG','Dec_TARG'):
    assert np.allclose(t[col][idx],j[col],rtol=0,atol=1e-8)
scale=Planck18.kpc_proper_per_arcmin(j['z_Spec'].astype(float)).value/60
rad=t['SH_ReffUV'][idx]*np.sqrt(t['SH_qUV'][idx])*scale
rad[~t['RE_UV_VALID'][idx]|(rad<=0)]=np.nan

def properties(m,r,re,oh):
    m,r,re,oh=[np.asarray(x,dtype=float) for x in (m,r,re,oh)]
    with np.errstate(invalid='ignore',divide='ignore'):
        return [m,r,r-m,r-np.log10(2*np.pi*re**2),np.where(oh>0,oh,np.nan)]
local=properties(s['sm_MEDIAN'],s['sfr_MEDIAN'],s['Re_kpc_u'],s['oh_MEDIAN'])
high=properties(j['logM'],np.log10(np.where(j['SFR_hb']>0,j['SFR_hb'],np.nan)),rad,j['logOH'])
panels=[
    ('logM',6,13,.2,1,r'$\log(M_*/M_\odot)$'),
    ('logSFR',-3,3,.2,1,r'$\log(\mathrm{SFR}/[M_\odot\,\mathrm{yr}^{-1}])$'),
    ('logsSFR',-15,-5,.2,2,r'$\log(\mathrm{sSFR}/\mathrm{yr}^{-1})$'),
    ('logSigmaSFR',-7,3,.2,2,r'$\log(\Sigma_{\mathrm{SFR}}/[M_\odot\,\mathrm{yr}^{-1}\,\mathrm{kpc}^{-2}])$'),
    ('OH',7,9.6,.1,.5,r'$12+\log(\mathrm{O/H})$')]
