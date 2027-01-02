"""Scan rank splits with identical pixel-noise draws. Exploratory, no p-values."""
from sii_z_precision_v3 import t, f, noise, out, wave, fit, np, pd, ratio, logn
from scipy.stats import wasserstein_distance
from multiprocessing import get_context
assert t.z.is_monotonic_increasing and t.z.is_unique and t.id.is_unique

def scan(i):
    a,b=t.iloc[:i],t.iloc[i:]
    row=dict(n1=i,n2=len(b),left=a.z.max(),right=b.z.min(),z1=a.z.median(),z2=b.z.median(),
             dz=b.z.median()-a.z.median(),mass1=a.logM.median(),mass2=b.logM.median(),
             W=wasserstein_distance(a.logM,b.logM))
    for k,sl in enumerate([slice(None,i),slice(i,None)],1):
        y=np.nanmean(f[sl],axis=0)
        simulated=y+noise[sl].sum(axis=0)/np.isfinite(f[sl]).sum(axis=0)
        draws=np.array([fit(wave,v)[0] for v in simulated])
        r16,r84=np.nanpercentile(draws,[16,84])
        l,h=np.interp([r84,r16],ratio[::-1],logn[::-1],left=np.nan,right=np.nan)
        row[f'nfit{k}']=np.isfinite(draws).sum()
        row[f'e{k}']=(h-l)/2
    row['imbalance']=np.maximum(row['e1']/row['e2'],row['e2']/row['e1'])
    row['eligible']=row['W']<=.04 and row['dz']>=2 and np.isfinite(row['imbalance'])
    return row

if __name__=='__main__':
    order=sorted(range(1,len(t)),key=lambda i:abs(i-17))
    rows=[]
    with get_context('spawn').Pool(4) as pool:
        for row in pool.imap_unordered(scan,order):
            rows.append(row)
            print(row['n1'],row['imbalance'],flush=True)
            pd.DataFrame(rows).sort_values('n1').to_csv(out/'split_scan.csv',index=False)
