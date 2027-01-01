"""Fibre SFR from DR7 MPA-JHU Balmer fluxes. Original selection is unchanged."""
from pathlib import Path
import numpy as np
from astropy.io import fits
from astropy.table import Table
from astropy.cosmology import Planck18
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

out=Path(__file__).resolve().parents[2]/'results/sdss_v3'
s=fits.getdata(out/'selected.fits',1)
# dust_extinction 1.7: G03_LMCAvg()(np.array([6562.8,4861.33])*u.AA)*3.41
ka,kb=2.5923396064861612,3.9691625407664706
ratio0=2.86
coef=7.9e-42*.63*ratio0
a,b,ea,eb=[s[k].astype(float) for k in ('H_ALPHA_FLUX','H_BETA_FLUX','H_ALPHA_FLUX_ERR','H_BETA_FLUX_ERR')]
z=s['Z'].astype(float)
ref=s['sfr_MEDIAN'].astype(float)
assert np.all(np.isfinite(z)&(z>0)) and np.isfinite(ref).all()
pa=np.isfinite(a)&(a>0)
pb=np.isfinite(b)&(b>0)
ok=pa&pb
err=np.isfinite(ea)&np.isfinite(eb)&(ea>0)&(eb>0)
sn3=ok&err&(a>3*ea)&(b>3*eb)
bd=np.divide(a,b,out=np.full(len(z),np.nan),where=ok)
raw=2.5*np.log10(bd/ratio0)/(kb-ka)
ebv=np.maximum(raw,0.)
fac=4*np.pi*Planck18.luminosity_distance(z).to_value('cm')**2*1e-17
lum=fac*b*10**(.4*kb*ebv)
sfr=coef*lum
log=np.log10(sfr)
delta=log-ref
positive=ok&(raw>=0)
np.testing.assert_allclose(sfr[positive],7.9e-42*.63*fac[positive]*a[positive]*10**(.4*ka*ebv[positive]),rtol=1e-10)
assert np.array_equal(np.isfinite(log),ok)
table=Table({k:s[k] for k in ('ROW_ID','GALAXY_ID','PLATEID','MJD','FIBERID','Z','H_ALPHA_FLUX','H_ALPHA_FLUX_ERR','H_BETA_FLUX','H_BETA_FLUX_ERR','sfr_MEDIAN')})
for k,v in dict(HA_POS=pa,HB_POS=pb,SFR_CALC=ok,ERR_OK=err,SN_BOTH_GT3=sn3,HA_HB=bd,EBV_RAW=raw,EBV_GAS=ebv,
                EBV_FLOOR=raw<0,L_HB_CORR=lum,SFR_HB=sfr,LOG_SFR_HB=log,DELTA_LOG_SFR=delta).items():
    table[k]=v
table['L_HB_CORR'].unit='erg/s'
table['SFR_HB'].unit='solMass/yr'
table.meta.update(KHA=ka,KHB=kb,INTRATIO=ratio0,COEFF=coef,COSMO='Planck18',IMF='Chabrier',DUST='G03 LMC average',RV=3.41)
table.write(out/'hbeta_sfr.fits',overwrite=True)
np.testing.assert_allclose(fits.getdata(out/'hbeta_sfr.fits')['LOG_SFR_HB'],log,equal_nan=True)
summary=[]
for name,m in [('positive_flux',ok),('positive_flux_valid_errors',ok&err),('both_SN_gt3',sn3),('other_positive',ok&~sn3)]:
    row=[name,m.sum(),(m&(raw<0)).sum(),np.median(ebv[m]),np.median(sfr[m]),np.median(ref[m]),*np.percentile(delta[m],[16,50,84]),np.sum(m&(abs(delta)>1))]
    print(row)
    summary.append(row)
import csv
with (out/'hbeta_summary.csv').open('w',newline='') as f:
    w=csv.writer(f)
    w.writerow('group n floor median_ebv median_sfr_hb median_log_mpa delta_p16 delta_median delta_p84 abs_delta_gt_1'.split())
    w.writerows(summary)
print('Ha only invalid, Hb only invalid, both invalid',sum(~pa&pb),sum(~pb&pa),sum(~pa&~pb),'max',np.nanmax(log))
plt.rcParams.update({'font.family':'STIXGeneral','mathtext.fontset':'stix','font.size':16,'axes.linewidth':1.4})
fig,axs=plt.subplots(1,2,figsize=(11.2,5.45),sharex=True,sharey=True,layout='constrained')
lim=(-3,3)
edges=np.linspace(*lim,121)
for ax,m,label in zip(axs,[ok,sn3],['Positive Balmer fluxes',r'Both lines: S/N $>3$']):
    counts=np.histogram2d(ref[m],log[m],bins=[edges,edges])[0]
    mesh=ax.pcolormesh(edges,edges,np.ma.masked_equal(counts.T,0),cmap='viridis',norm=LogNorm(1,1200),rasterized=True)
    ax.plot(lim,lim,'--',lw=1.4,color='firebrick')
    ax.text(.04,.96,f'{label}\n$N$ = {m.sum():,}',transform=ax.transAxes,va='top',bbox=dict(facecolor='white',alpha=.94,edgecolor='none'))
    ax.text(.96,.04,f'{int(m.sum()-counts.sum()):,} outside axes',transform=ax.transAxes,ha='right',fontsize=13)
    ax.set(xlim=lim,ylim=lim,aspect='equal')
    ax.tick_params(direction='in',top=True,right=True,length=6,width=1.3)
    ax.set_xlabel(r'$\log\,\mathrm{SFR}_{\rm MPA\! -\! JHU,\,fiber}$')
axs[0].set_ylabel(r'$\log\,\mathrm{SFR}_{\mathrm{H}\beta,\,\mathrm{fiber}}$')
fig.colorbar(mesh,ax=axs,label='Galaxies per bin',shrink=.83,extend='max')
for ext in ['pdf','png']:fig.savefig(out/f'hbeta_vs_mpa.{ext}',dpi=200)
