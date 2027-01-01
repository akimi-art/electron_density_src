"""Shared SDSS DR7 plotting sample. No S/N cut or upper uncertainty limit."""
from pathlib import Path
import numpy as np
from astropy.io import fits
from astropy.cosmology import Planck18
from scipy.optimize import brentq

root=Path(__file__).resolve().parents[2]/'results'
def factor(z):
    return 4*np.pi*Planck18.luminosity_distance(z).to_value('cm')**2

def rebuilt_sample(with_ids=False):
    """Science selection comes from build_sdss_v3, never from the plot limits."""
    with fits.open(root/'sdss_v3/audit.fits') as hd:
        t=hd[1].data
        take=t['LZ_INPUT'] & np.isfinite(t['LOG_L6731'])
        z=t['Z'][take]
        lum=t['LOG_L6731'][take]
        sel=t['SELECTED'][take]
        visible=(z<=.4)&(lum>=36)&(lum<=43)
        result=(z,lum,sel,visible,hd[1].header['ZMAX'])
        if with_ids:
            return (*result,np.column_stack([t[k][take] for k in ('PLATEID','MJD','FIBERID')]))
        return result


def sdss_sample(with_ids=False, *, apply_sky=False):
    if apply_sky:
        return rebuilt_sample(with_ids)
    # Historical pre-sky control for the mask comparison and original target export.
    zmax=brentq(lambda z: factor(z)*1e-17-1e39,.001,.4)
    with fits.open(root/'fits/mpajhu_dr7_v5_2_master_v2_Ka03_Reu.fits') as hd:
        t=hd[1].data
        z=t['Z'].astype(float)
        f=t['SII_6731_FLUX'].astype(float)*1e-17
        quality=t['MASS_OK'] & t['SFR_OK'] & t['RE_SANE_u']
        ok=t['IS_PRIMARY'] & t['COORD_Z_VALID'] & t['NOT_AGN_V2'] & np.isfinite(f) & (f>0) & (z>0)
        ok &= (z<=.4) & (t['Z_WARNING']==0) & np.isfinite(t['Z_ERR']) & (t['Z_ERR']>0)
        for line in ('SII_6717','SII_6731'):
            err=t[line+'_FLUX_ERR']
            ok &= np.isfinite(t[line+'_FLUX']) & np.isfinite(err) & (err>0)
        if with_ids or apply_sky:
            ids=np.column_stack([t[k][ok] for k in ("PLATEID","MJD","FIBERID")]).astype(int)
        z,f,quality=z[ok],f[ok],quality[ok]
    lum=np.log10(factor(z)*f)
    sel=quality & (z<zmax) & (lum>39) & (lum<43)
    assert np.isclose(factor(zmax)*1e-17,1e39,rtol=1e-9)
    visible=(z<=.4)&(lum>=36)&(lum<=42)
    if with_ids:
        return z,lum,sel,visible,zmax,ids
    return z,lum,sel,visible,zmax
