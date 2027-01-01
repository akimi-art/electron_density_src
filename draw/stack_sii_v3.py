"""DR7 catalog and DR4 rest-frame f_lambda stacks, no S/N cuts."""
from physical_samples_v3 import root, s, j, local, high, panels
from astropy.io import fits
import numpy as np
import pandas as pd

out = root/'sii_stacks_v3'
out.mkdir(exist_ok=True)
bins = pd.read_csv(root/'table/physical_bins_v3.csv', float_precision='round_trip')
rng = np.random.default_rng(6731)
paths = {}
for p in (root.parent/'data/data_JADES/JADES_DR4/JADES_DR4_full_spectra').glob('*/*x1d.fits'):
    key = p.name.split('_')[4], p.parent.name[-5:]
    assert key not in paths
    paths[key] = p

from sii_pixels_v3 import wave, extract_pixels
side = (wave < 6705) | (wave > 6740)
core = ~side

def read(row, setting):
    tier, num = row['Unique_ID'].rsplit('_',1)
    path = paths[tier+'-'+num.zfill(8), setting[:5].upper()]
    flux, _ = extract_pixels(path,row)
    return flux, path.name

spectra, audit = [], []
for row in j:
    y, file = read(row,row['S2_6732_filter'])
    if not np.isfinite(y[core]).all() and row['S2_6718_filter'][:5]!=row['S2_6732_filter'][:5]:
        alt, name = read(row,row['S2_6718_filter'])
        if np.isfinite(alt[core]).sum()>np.isfinite(y[core]).sum():
            y,file = alt,name
    spectra.append(y)
    audit.append([row['Unique_ID'],file,np.isfinite(y[core]).sum(),np.nanmedian(y[side])])
audit = pd.DataFrame(audit,columns=['id','file','core_pixels','continuum'])
audit.to_csv(out/'dr4_inputs.csv',index=False)
print(len(audit), (audit.continuum<=0).sum(), audit.core_pixels.value_counts())
spectra = np.array(spectra)
a,b = (s[k].astype(float) for k in ('SII_6717_FLUX','SII_6731_FLUX'))
assert np.isfinite(a+b).all() and (b>0).all()
audit_sd = pd.DataFrame({k:s[k].astype(float) for k in s.names if k.startswith("SII_")})
audit_sd["ROW_ID"] = s["ROW_ID"].astype(int)
audit_sd["max_abs_flux"] = np.maximum(abs(a),b)
audit_sd.nlargest(100,"max_abs_flux").to_csv(out/"dr7_top100.csv",index=False)
# Apply once across the selected DR7 galaxies, before any property binning.
errors = audit_sd[['SII_6717_FLUX_ERR','SII_6731_FLUX_ERR']].to_numpy()
assert np.isfinite(errors).all() and (errors > 0).all()
limits = np.percentile(errors, 99.9, axis=0)
bad = errors > limits
keep = ~bad.any(axis=1)
audit_sd['reject6717'], audit_sd['reject6731'] = bad.T
audit_sd.loc[~keep].to_csv(out/'dr7_rejected.csv',index=False)
fits.BinTableHDU(data=s[keep]).writeto(out/'dr7_stack_input.fits',overwrite=True)
print('limits, rejected by line, kept:',limits,bad.sum(axis=0),keep.sum())
sd, dr = [], []
for r in bins.itertuples():
    i = [p[0] for p in panels].index(r.quantity)
    x = (local if r.sample=='local' else high)[i]
    m = (x>=r.left)&(x<r.right)
    assert m.sum()==r.N
    if r.sample=='local':
        m &= keep
        u,v = a[m],b[m]
        assert len(u)>1
        # Paired galaxy bootstrap, retaining signed 6717 fluxes.
        ratios = []
        for _ in range(20):
            idx = rng.integers(len(u),size=(25,len(u)))
            ratios.extend(u[idx].sum(1)/v[idx].sum(1))
        peak = abs(u).argmax()
        sd.append([r.quantity,r.bin,len(u),np.median(s["Z"][m]),u.mean(),v.mean(),u.sum()/v.sum(),
                   *np.percentile(ratios,[16,84]),v.max()/v.sum(),v.sum()**2/(v@v),
                   (u.sum()-u[v.argmax()])/(v.sum()-v.max()),
                   s["ROW_ID"][m][peak],(u.sum()-u[peak])/(v.sum()-v[peak]),
                   np.median(u),np.median(v),r.N,r.N-len(u),*np.percentile(x[m],[16,50,84])])
    else:
        f = spectra[m]
        n = np.isfinite(f).sum(0)
        assert n.min()>0
        mean = np.nanmean(f,axis=0)
        boot = rng.multinomial(len(f),np.full(len(f),1/len(f)),size=500)
        means = (boot @ np.nan_to_num(f))/(boot @ np.isfinite(f).astype(float))
        np.savez_compressed(out/f'{r.quantity}_{r.bin}.npz',wave=wave,bootstrap=means,
                            ids=audit.id[m].to_numpy(dtype=str),flux=f)
        v = j["F6731_cgs"][m].astype(float)
        top = v.argmax()
        dr.append(pd.DataFrame(dict(quantity=r.quantity,bin=r.bin,N=r.N,median_z=r.median_z,
                  top_id=audit.id[m].iloc[top],max_share6731=v.max()/v.sum(),
                  mean_drop_top=np.nanmean(np.delete(f,top,axis=0),axis=0),
                  wave_A=wave,n_pixel=n,mean_flux=mean,median_flux=np.nanmedian(f,axis=0),
                  mean_boot_std=means.std(0,ddof=1))))
pd.DataFrame(sd,columns='quantity bin N median_z mean6717 mean6731 ratio ratio_p16 ratio_p84 max_share6731 neff6731 ratio_drop_top top_abs6717_id ratio_drop_abs6717 median6717 median6731 N_before N_removed p16 median p84'.split()).to_csv(out/'dr7_catalog.csv',index=False)
d = pd.concat(dr)
d.to_csv(out/'dr4_spectra.csv',index=False)
print(len(sd),len(dr), (d.N-d.n_pixel).max())
