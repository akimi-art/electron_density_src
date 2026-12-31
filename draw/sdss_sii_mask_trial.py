"""Compare five DR7 mask bits on identical input spectra. Cache extracted bits only."""
from pathlib import Path
import numpy as np
import pandas as pd
from astropy.io import fits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sdss_sii_quality import sdss_sample,factor,root

out=root/'figure'
ids=['PLATEID','MJD','FIBERID']
cache=out/'sdss_sii_mask_bits.csv'
z,L,sel,visible,zmax,keys=sdss_sample(with_ids=True)
ref=pd.DataFrame(keys[visible],columns=ids).assign(z=z[visible],logL=L[visible],selected=sel[visible])
ref=ref.set_index(ids,verify_integrity=True)
print(len(ref),ref.index.droplevel(2).nunique(),flush=True)
examples=pd.read_csv(out/'sdss_sii6731_vertical_examples.csv').set_index(ids)
bits=sum(1<<b for b in [22,23,24,27,28])
records={}
if cache.exists():
    records=pd.read_csv(cache).set_index(ids).to_dict('index')

def extract(key,h,andmask,ormask,trial):
    if key not in ref.index:return
    red=ref.at[key,'z']
    centers=np.rint((np.log10(np.array([6718.29,6732.67])*(1+red))-h['COEFF0'])/h['COEFF1']).astype(int)
    pixels=centers[:,None]+np.arange(-1,2)
    if pixels.min()<0 or pixels.max()>=len(andmask):return
    row={'trial':trial}
    for label,mask in [('AND',andmask),('OR',ormask)]:
        for line,v in zip(['6717','6731'],np.bitwise_or.reduce(mask[pixels],axis=1)):
            row[label+line]=int(v)&bits
    records[key]=row

import argparse
parser=argparse.ArgumentParser()
parser.add_argument('--catalog',type=Path,help='Use the remote mask catalog on the matched sample')
args=parser.parse_args()
stem='sdss_sii_mask_trial'
if args.catalog:
    t=pd.read_csv(args.catalog, usecols=ids+['z','status','AND6717','AND6731','OR6717','OR6731'])
    t=t.loc[t.status=='ok'].set_index(ids,verify_integrity=True)
    if t.empty or not t.index.isin(ref.index).all():
        raise ValueError('Check mask IDs')
    if not np.allclose(t.z,ref.loc[t.index,'z'],atol=1e-10,rtol=0):
        raise ValueError('Sample redshifts differ')
    d=ref.join(t.drop(columns=['z','status']).astype('int64'),how='inner')
    print('Matched:',len(d),'Missing or invalid:',len(ref)-len(d))
    stem='sdss_sii_mask_all' if len(d)==len(ref) else 'sdss_sii_mask_partial'
else:
    tmp=Path('/private/tmp')
    for p in tmp.glob('spPlate-????-?????.fits'):
        with fits.open(p) as hd:
            h=hd[0].header
            for i,f in enumerate(hd[5].data['FIBERID']):
                extract((h['PLATEID'],h['MJD'],int(f)),h,hd[2].data[i],hd[3].data[i],True)
    for folder,trial in [(root.parent/'sdss_dr7_plate0644_galaxies',True),(tmp/'sii_dr7_examples',False)]:
        for p in folder.glob('spSpec-*.fit'):
            with fits.open(p) as hd:
                h=hd[0].header
                key=tuple(h[k] for k in ids)
                if key in ref.index and key not in records:
                    extract(key,h,hd[6].data['andMask'],hd[6].data['orMask'],trial)
    t=pd.DataFrame.from_dict(records,orient='index')
    t.index.names=ids
    t.to_csv(cache)
    d=ref.join(t,how='inner')
for lab in ['AND','OR']:
    d[lab]=(d[lab+'6717']|d[lab+'6731'])!=0
assert not (d.AND&~d.OR).any()
if args.catalog:
    g=d
else:
    ex=d.loc[examples.index]
    ex.to_csv(out/'sdss_sii_mask_examples.csv')
    print(ex[['z','AND6731','OR6731','AND','OR']])
    print(ex[['AND','OR']].sum())
    g=d[d.trial].copy()
    g.to_csv(out/'sdss_sii_mask_trial.csv')
print(g.groupby(level=[0,1]).size())
plt.rcParams.update({'font.family':'STIXGeneral','mathtext.fontset':'stix','font.size':18,'axes.linewidth':1.5})
fig,axes=plt.subplots(1,3,figsize=(16,5.8),sharex=True,sharey=True)
fig.subplots_adjust(left=.08,right=.985,bottom=.205,top=.98,wspace=.02)
zz=np.linspace(.001,.4,500)
for ax,name,keep in zip(axes,['Original','AND mask','OR mask'],[np.ones(len(g),bool),~g.AND,~g.OR]):
    a=g[keep]
    print(name,len(a),a.selected.sum(),len(a[a.logL>41.2]),flush=True)
    for flag,c in [(False,'#858585'),(True,'firebrick')]:
        b=a[a.selected==flag]
        ax.scatter(b.z,b.logL,s=3 if args.catalog else 13,alpha=.17 if args.catalog else .68,c=c,lw=0,rasterized=bool(args.catalog))
    ax.axhline(39,color='black',lw=1.4)
    ax.axvline(zmax,color='black',lw=1.2)
    ax.plot(zz,np.log10(factor(zz)*1e-17),color='#244260',lw=1.3)
    ax.set(xlim=(0,.4),ylim=(36,42),xticks=[.05,.15,.25,.35],yticks=[37,39,41])
    ax.text(.04,.96,name,transform=ax.transAxes,va='top',fontsize=21)
    ax.text(.96,.07,f'$N={len(a)}$\nSelected: {a.selected.sum()}',ha='right',transform=ax.transAxes)
    ax.tick_params(direction='in',top=True,right=True,length=7,width=1.5)
fig.supxlabel('Redshift $z$',y=.018,fontsize=25)
fig.supylabel(r'$\log [L(\mathrm{[S\,II]}\,\lambda6731)\,/\,{\rm erg\,s^{-1}}]$',y=.59,fontsize=23)
for ext in ['png','pdf']:fig.savefig(out/f'{stem}.{ext}',dpi=180)
