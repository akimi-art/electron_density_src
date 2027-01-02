"""Compare aperture heights for the matched 11, holding DR3 redshifts fixed."""
from pathlib import Path
import numpy as np
import pandas as pd
from astropy.io import fits
from sii_pixels_v3 import wide_wave as x, extract_pixels
from sii_fit_v3 import fit, ratio, logn

out = Path(__file__).resolve().parents[2]/'results/sii_stacks_v3/matched_z4'
members = pd.read_csv(out/'members.csv', float_precision='round_trip')
assert len(members) == members.id.nunique() == 11
records = []
for tag, ext in [('DR3','EXTRACT1D'), ('DR4','EXTRACT5PIX1D'), ('DR4','EXTRACT3PIX1D')]:
    flux, noise, heights = [], [], []
    rng = np.random.default_rng(6731)
    for row in members.to_dict('records'):
        path = row[tag]
        heights.append(fits.getheader(path, 0 if tag=='DR3' else ext)['APERFH'])
        f, T = extract_pixels(path, {'z_Spec':row['z3']}, x, ext)
        flux.append(f)
        noise.append(rng.normal(size=(1000,T.shape[1]))@T.T)
    print(ext, heights, flush=True)
    assert len(set(heights)) == 1
    num = np.isfinite(flux).sum(0)
    assert num.min() > 0
    y = np.nanmean(flux,0)
    sims = y + np.sum(noise,0)/num
    r = fit(x,y,True)[0]
    draws = np.array([fit(x,v,True)[0] for v in sims])
    l,h = np.nanpercentile(draws,[16,84])
    ne = 10**np.interp([r,h,l],ratio[::-1],logn[::-1],left=np.nan,right=np.nan)
    records.append([tag,ext,heights[0],num.min(),r,l,h,*ne,np.isfinite(draws).sum()])
df = pd.DataFrame(records,columns='release extension APERFH min_N R R16 R84 ne ne_lo ne_hi fits'.split())
print(df.to_string(index=False))
df.to_csv(out/'apertures.csv',index=False)
