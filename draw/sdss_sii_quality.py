"""Shared SDSS DR7 plotting sample. No S/N cut or upper uncertainty limit."""
from pathlib import Path
import numpy as np
from astropy.io import fits
from astropy.cosmology import Planck18
from scipy.optimize import brentq

root=Path(__file__).resolve().parents[2]/'results'
def factor(z):
    return 4*np.pi*Planck18.luminosity_distance(z).to_value('cm')**2

def sky_keep(ids, z):
    """Condition 3: require valid, clean AND masks at both [S II] centers."""
    import pandas as pd
    keys = ['PLATEID','MJD','FIBERID']
    catalog = pd.read_csv(root/'sdss_sky/dtn26_sdss_sii_plate_masks.csv.gz',
                          usecols=keys+['z','status','AND_pixels'])
    ordered = catalog.set_index(keys, verify_integrity=True).reindex(
        pd.MultiIndex.from_arrays(ids.T, names=keys))
    if not np.allclose(z, ordered.z, atol=1e-10, rtol=0):
        raise ValueError('Check SDSS sky catalog IDs and redshifts')
    valid = ordered.status.eq('ok').to_numpy()
    # Six pixels in order: 6717(-1,0,+1), 6731(-1,0,+1).
    pixels = np.array([row.split(';') for row in ordered.AND_pixels[valid]], dtype=np.int64)
    if pixels.shape != (valid.sum(),6):
        raise ValueError('Invalid AND pixel layout')
    keep = valid.copy()
    # NOSKY, BRIGHTSKY, NODATA, BADSKYCHI, REDMONSTER.
    sky_bits = sum(1 << bit for bit in (22, 23, 24, 27, 28))
    keep[valid] = ((pixels[:,1] | pixels[:,4]) & sky_bits) == 0
    return keep


def sdss_sample(with_ids=False, *, apply_sky=False):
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
    if apply_sky:
        # Mask catalog covers only the plotted luminosity interval.
        accepted = np.zeros_like(visible)
        accepted[visible] = sky_keep(ids[visible], z[visible])
        visible &= accepted
        sel &= accepted
    if with_ids:
        return z,lum,sel,visible,zmax,ids
    return z,lum,sel,visible,zmax
