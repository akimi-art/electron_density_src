"""Export every DR7 MPA-JHU observation, including nonpositive catalog redshifts."""
from pathlib import Path
from astropy.io import fits
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parents[2]
out = root/'results/sdss_sky'
keys = ['PLATEID', 'MJD', 'FIBERID']
with fits.open(root/'data/data_SDSS/DR7/fits_files/gal_info_dr7_v5_2.fit') as hd:
    t = hd[1].data
    df = pd.DataFrame({k: t[k].astype(int) for k in keys})
    df['z'] = t['Z'].astype(float)
assert len(df)==927552 and not df.duplicated(keys).any() and np.isfinite(df.z).all()
old = pd.read_csv(out/'sdss_sii_targets.csv.gz')
matched = old.merge(df,on=keys,validate='one_to_one')
assert len(matched)==len(old) and np.allclose(matched.z_x,matched.z_y,rtol=0,atol=1e-10)
print(len(df),df.groupby(keys[:2]).ngroups,len(matched))
df.sort_values(keys).to_csv(out/'dr7_all_targets.csv.gz',index=False,
                             compression={'method':'gzip','compresslevel':4,'mtime':0})
