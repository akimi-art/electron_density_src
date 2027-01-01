"""Freeze stacking bins before measuring line ratios. Intervals are [left,right)."""
import numpy as np
import pandas as pd
from physical_samples_v3 import root, s, j, local, high, panels


def boundaries(x, width, sample):
    if sample == 'high_z':
        # Largest number of quantile bins up to four with >=75 objects each.
        for k in range(min(4, len(x)//75), 0, -1):
            # Split only between distinct values, choosing nearest target ranks.
            unique, ranks = np.unique(x, return_counts=True)
            ranks = ranks.cumsum()[:-1]
            gaps = (unique[1:] + unique[:-1])/2
            cuts = [gaps[np.argmin(abs(ranks-i*len(x)/k))] for i in range(1,k)]
            edges = np.r_[-np.inf, cuts, np.inf]
            if np.min(np.histogram(x, edges)[0]) >= 75:
                return edges
        raise ValueError('Too few high-z objects')
    grid = np.arange(np.floor(x.min()/width), np.ceil(x.max()/width)+1)
    cuts = np.round(grid*width, 8)
    n = np.searchsorted(np.sort(x), cuts)
    # Pool sparse tails into the adjacent bins while retaining all valid rows.
    edges = [-np.inf]
    last = 0
    for cut, count in zip(cuts, n):
        if count-last >= 500 and len(x)-count >= 500:
            edges.append(cut)
            last = count
    return np.r_[edges, np.inf]


rows = []
for sample, values, redshift in [('local', local, s['Z']), ('high_z', high, j['z_Spec'])]:
    for (name, _, _, width, *_), v in zip(panels, values):
        valid = np.isfinite(v)
        x, z = v[valid], redshift[valid].astype(float)
        assert np.isfinite(z).all()
        edges = boundaries(x, width, sample)
        counts = []
        for i, (left, right) in enumerate(zip(edges, edges[1:]), 1):
            take = (x >= left) & (x < right)
            counts.append(take.sum())
            rows.append([name, sample, i, left, right, take.sum(), np.median(z[take]),
                         *np.percentile(x[take], [16,50,84])])
        assert sum(counts) == valid.sum() and min(counts) >= (75 if sample=='high_z' else 500)

table = pd.DataFrame(rows, columns='quantity sample bin left right N median_z p16 median p84'.split())
out = root/'table'/'physical_bins_v3.csv'
table.to_csv(out, index=False)
check = pd.read_csv(out, float_precision='round_trip')
pd.testing.assert_frame_equal(check, table, check_exact=True)
print(table.groupby(['quantity','sample']).N.agg(['size','min','sum']))
print(table.query("sample=='high_z'").iloc[:,:7].round(4).to_string(index=False))
