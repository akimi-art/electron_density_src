"""Export the exact visible sample, including catalog z, for the remote mask job."""
import pandas as pd
from sdss_sii_quality import sdss_sample, root

z, lum, sel, visible, _, ids = sdss_sample(with_ids=True)
keys = ['PLATEID', 'MJD', 'FIBERID']
table = pd.DataFrame(ids[visible], columns=keys)
table['z'] = z[visible]
assert not table.duplicated(keys).any()
out = root/'sdss_sky'
out.mkdir(exist_ok=True)
table.sort_values(keys).to_csv(out/'sdss_sii_targets.csv.gz',index=False)
print(len(table), table[keys[:2]].drop_duplicates().shape[0])
