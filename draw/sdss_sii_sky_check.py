"""Inspect DR7 spSpec flux alongside same-fiber spPlate sky."""
from pathlib import Path
import numpy as np
from astropy.io import fits
import matplotlib.pyplot as plt
import pandas as pd
root=Path(__file__).resolve().parents[2]
out=root/'results/figure'
src=root/'data/data_SDSS/DR7/spSpec_examples'
cat=pd.read_csv(out/'sdss_sii6731_vertical_examples.csv')
plt.rcParams.update({'font.family':'STIXGeneral','mathtext.fontset':'stix','font.size':19,'axes.labelsize':23,'axes.titlesize':21})
fig,axs=plt.subplots(3,1,figsize=(12,10),sharey=True,layout='constrained')
for ax,(p,m,f) in zip(axs,[(521,52326,157),(416,51811,626),(1514,52931,513)]):
    d,h=fits.getdata(src/f'spSpec-{m}-{p:04}-{f:03}.fit',0,header=True)
    w=10**(h['COEFF0']+h['COEFF1']*np.arange(d.shape[1]))
    z=cat.query('PLATEID==@p and MJD==@m and FIBERID==@f').Z.item()
    l,r=np.array([6718.29,6732.67])*(1+z)
    skyfile=src/f'sky-{p:04}-{m}-{f:03}.npz'
    plate=Path('/private/tmp')/f'spPlate-{p:04}-{m}.fits'
    if plate.exists():
        with fits.open(plate) as hd:
            hdr=hd[0].header
            wave=10**(hdr['COEFF0']+hdr['COEFF1']*np.arange(hdr['NAXIS1']))
            assert hdr['PLATEID']==p and hdr['MJD']==m
            assert hd[5].data['FIBERID'][f-1]==f
            np.savez(skyfile,w=wave,sky=hd[6].data[f-1])
    with np.load(skyfile) as a:
        ax.step(a['w'],a['sky'],where='mid',color='#0066B3',lw=2.3,label='Sky')
    ax.step(w,d[0],where='mid',color='#111111',lw=2.1,label='Sky-subtracted flux')
    for pos,label in [(l,'[S II] 6717'),(r,'[S II] 6731')]:
        ax.axvline(pos,color='#CE321C',ls='--',lw=2.0)
        ax.text(pos,.97,label,transform=ax.get_xaxis_transform(),va='top',ha='center',
                color='#BF2916',bbox=dict(fc='white',ec='none',pad=1))
    ax.set(xlim=(l-24,r+24),ylim=(-4,121))
    ax.ticklabel_format(axis='x',useOffset=False)
    ax.set_title(f'{p:04}-{m}-{f:04}     z = {z:.6f}',loc='left')
    ax.tick_params(direction='in')
axs[0].legend(ncol=2,loc='lower right',bbox_to_anchor=(1,1),columnspacing=1,handlelength=1.5,frameon=False,fontsize=19)
fig.supylabel(r'$f_\lambda$  [$10^{-17}$ erg s$^{-1}$ cm$^{-2}$ Å$^{-1}$]')
axs[-1].set_xlabel('Observed wavelength [Å]')
for ext in ['png','pdf']:fig.savefig(out/f'sdss_sii_sky_check.{ext}',dpi=180)
