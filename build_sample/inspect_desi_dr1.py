from pathlib import Path
from astropy.io import fits
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parents[2]
out=root/'results/desi_dr1'
out.mkdir(parents=True,exist_ok=True)
ids={'BGS':[],'ELG':[]}
paths=set()
bins=np.arange(0,2.021,.02)
hist={k:np.zeros(len(bins)-1,int) for k in ids}
for prog in ('bright','dark'):
    with fits.open(root/f'data/data_DESI/DESI_DR1/catalog/desi_dr1_subset/dr1_bgs_elg_{prog}.fits.gz',character_as_bytes=True) as hd:
        t=hd[1].data
        flags=t['DESI_TARGET']
        pix=t['HEALPIX']
        z=t['Z']
        ok=(t['SPECTYPE']==b'GALAXY')&(t['ZWARN']==0)&(t['COADD_FIBERSTATUS']==0)&np.isfinite(z)&(z>0)
        print(prog,len(t),len(np.unique(pix)),pix.min(),pix.max(), 'nonprimary',sum(~t['ZCAT_PRIMARY']))
        for h in np.unique(pix):
            paths.add(f'main/{prog}/{h//100}/{h}/coadd-main-{prog}-{h}.fits')
        for k,bit in [('BGS',60),('ELG',1)]:
            target=(flags&(1<<bit))!=0
            ids[k].append(t['TARGETID'][target].copy())
            a=z[target&ok]
            print(k,target.sum(),len(a),np.median(a) if len(a) else '-',sum(a<=9800/6732.67-1),sum(a<=9800/3729.88-1),sum((a>=.8)&(a<1.2)),flush=True)
            hist[k]+=np.histogram(a,bins)[0]
(out/'coadds.txt').write_text('\n'.join(sorted(paths))+'\n')
for k in ids:
    arr=np.sort(np.concatenate(ids[k]))
    ids[k]=arr[np.r_[True,arr[1:]!=arr[:-1]]]
    print(k,'unique',len(ids[k]))
print('both',len(np.intersect1d(*ids.values(),assume_unique=True)))
fig,ax=plt.subplots(figsize=(9,4.5),layout='constrained')
for k,c in zip(ids,['#b14232','#23668a']):
    ax.stairs(hist[k]/1000,bins,label=k,color=c,lw=2)
for w,label in [(6732.67,'[S II]'),(3729.88,'[O II]')]:
    x=9800/w-1
    ax.axvline(x,ls='--',lw=1,color='.35')
    ax.text(x+.02,.70,label,transform=ax.get_xaxis_transform())
ax.set(xlabel='Redshift $z$',ylabel='Spectra per 0.02 bin (thousands)',xlim=(0,2),ylim=(0,None))
ax.legend(frameon=False)
fig.savefig(out/'redshift.png',dpi=180)
