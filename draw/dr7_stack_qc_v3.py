"""Sensitivity of DR7 ratio of sums to paired cuts. No changes to selection."""
from physical_samples_v3 import root, s, local, panels
import numpy as np
import pandas as pd

out = root/'sii_stacks_v3'
bins = pd.read_csv(root/'table/physical_bins_v3.csv', float_precision='round_trip')
f = np.array([s['SII_'+k+'_FLUX'] for k in ('6717','6731')],float)
e = np.array([s['SII_'+k+'_FLUX_ERR'] for k in ('6717','6731')],float)
assert np.isfinite(f).all() and np.isfinite(e).all() and (e>0).all()
masks = {'raw':np.ones(len(s),bool)}
for q in (99,99.5,99.9,99.95):
    masks[f'err_{q}'] = (e<=np.percentile(e,q,axis=1,keepdims=True)).all(axis=0)

masks["err_99.9_SF"] = masks["err_99.9"] & (s["BPT_CLASS"]==0)
masks["SF_only"] = s["BPT_CLASS"]==0
def trim(x,q):
    lo,hi = np.percentile(x,[q,100-q],axis=1,keepdims=True)
    return ((x>=lo)&(x<=hi)).all(axis=0)

masks['flux_global_1'] = trim(f,1)
rows = []
for i,(name,*_) in enumerate(panels):
    x = local[i]
    for r in bins.query("sample=='local' and quantity==@name").itertuples():
        idx = np.flatnonzero((x>=r.left)&(x<r.right))
        assert len(idx)==r.N
        cuts = {k:m[idx] for k,m in masks.items()}
        for q in (1,2):
            cuts[f'flux_bin_{q}'] = trim(f[:,idx],q)
        for method, keep in cuts.items():
            ids = idx[keep]
            a,b = f[:,ids]
            ratio = a.sum()/b.sum()
            delta = abs((a.sum()-a)/(b.sum()-b)-ratio)
            rows.append([name,r.bin,method,r.N,len(ids),np.median(s['Z'][ids]),a.mean(),b.mean(),
                         ratio,delta.max(),s['ROW_ID'][ids[delta.argmax()]],e[:,ids].max()])
df = pd.DataFrame(rows,columns='quantity bin method N_before N median_z mean6717 mean6731 ratio max_delta influential_id max_err'.split())
if (out/"dr7_catalog_raw.csv").exists():
    assert np.allclose(df.query("method=='raw'").ratio,pd.read_csv(out/"dr7_catalog_raw.csv").ratio)
df.to_csv(out/'dr7_qc_bins.csv',index=False)
stats = []
for method,d in df.groupby('method'):
    removed = (d.N_before-d.N)/d.N_before
    stats.append([method,(~masks[method]).sum() if method in masks else np.nan,
                  100*removed.mean(),d.ratio.min(),d.ratio.max(),d.max_delta.max(),d.max_err.max()])
summary = pd.DataFrame(stats,columns='method excluded_unique mean_bin_removed_pct min_ratio max_ratio max_delta max_err'.split())
summary.to_csv(out/'dr7_qc_summary.csv',index=False)
print(summary.to_string(index=False))
print(df.query("method=='err_99.9'").nlargest(3,'max_delta'))
