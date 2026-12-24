from pathlib import Path
import numpy as np
from astropy.io import fits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parents[2]
dr=root/'data/data_JADES/JADES_DR4'
fig,axes=plt.subplots(2,1,figsize=(10,6.8),layout='constrained')
with fits.open(next((dr/'catalog').glob('Combined*.fits'))) as hd:
    obs=hd[1].data
    for ax,key,group,logl in zip(axes,['goods-n-mediumhst_3982','goods-s-mediumjwst_59282'],['Nishigaki','Other DR4'],[44.38,43.35]):
        j=list(obs['Unique_ID']).index(key)
        z=obs['z_Spec'][j]
        line=hd['R1000_5pix'].data[j]
        gr=line['S2_6732_filter'][:5].upper()
        tier,n=key.split('_')
        path,=(dr/'JADES_DR4_full_spectra'/('JADES_DR4_'+gr)).glob(f'*_{tier}-{n.zfill(8)}_*x1d.fits')
        t=fits.getdata(path,'EXTRACT5PIX1D')
        x=t['WAVELENGTH']*1e4/(1+z)
        y=t['FLUX']*1e20
        e=t['FLUX_ERR']*1e20
        ok=np.isfinite(y+e)&(e>0)
        m=(x>6660)&(x<6790)
        ax.set_facecolor('#e5e8ec')
        dx=np.median(np.diff(x[m]))
        for w in x[m&ok]:ax.axvspan(w-dx*.501,w+dx*.501,color='white',lw=0)
        ax.axhline(0,color='#9ba6af',lw=.9)
        for w,label,align in [(6718.29,'[S II] 6716','right'),(6732.68,'[S II] 6731','left')]:
            ax.axvline(w,color='#bd4827',ls='--',lw=1.4)
            ax.text(w,.96,label,ha=align,va='top',transform=ax.get_xaxis_transform(),color='#a4351b',backgroundcolor='white')
        ax.errorbar(x[m],np.where(ok,y,np.nan)[m],e[m],fmt='o-',ms=3.5,color='#12496b',ecolor='#83afc8',lw=1.25)
        ax.set_xlim(6670,6780)
        lo,hi=ax.get_ylim()
        ax.set_ylim(lo,hi+.18*(hi-lo))
        ax.set_title(f'{group}   /   {key}     z = {z:.5f}',loc='left',fontsize=12)
        ax.set_title(f'{gr}  ·  5pix     log L = {logl}',loc='right',fontsize=11)
        ax.set_ylabel(r'$f_\lambda$  [$10^{-20}$ erg s$^{-1}$ cm$^{-2}$ Å$^{-1}$]')
        print(key,line['S2_6732_flux']/line['S2_6732_flux_err'])
axes[-1].set_xlabel('Rest wavelength (vacuum, Å)')
fig.supxlabel('Blue: observed flux density ± 1σ      Dashed: expected lines      Gray: no valid flux or uncertainty',fontsize=10)
for ext in ('png','pdf'):
    fig.savefig(root/'results/figure'/('dr4_sii_outliers.'+ext),dpi=180)
