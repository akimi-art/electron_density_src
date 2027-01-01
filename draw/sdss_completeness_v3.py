"""DR7 v3 retention under the lower [S II] 6731 luminosity cut alone."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import numpy as np
import pandas as pd
from astropy.io import fits

root = Path(__file__).resolve().parents[2]/'results'
out = root/'sdss_v3'
t = fits.getdata(root/'fits/mpajhu_dr7_v5_2_master.fits')
s, header = fits.getdata(out/'audit.fits', 1, header=True)
assert np.array_equal(t['ROW_ID'], s['ROW_ID'])
# Nonpositive measured fluxes fail the lower threshold but belong in the denominator.
den = s['LZ_INPUT'] & (s['Z'] < header['ZMAX']) & ~(s['LOG_L6731'] >= 43)
num = den & (s['LOG_L6731'] > 39)
assert np.array_equal(num, s['SELECTED'])
assert np.array_equal(s['ROW_ID'][num], fits.getdata(out/'selected.fits')['ROW_ID'])
assert np.isfinite(t['SII_6731_FLUX'][den]).all()
mass = t['sm_MEDIAN'].astype(float)
sfr = t['sfr_MEDIAN'].astype(float)
ssfr = sfr - mass
with np.errstate(invalid='ignore',divide='ignore'):
    sigma = sfr - np.log10(2*np.pi*t['Re_kpc_u'].astype(float)**2)
oh = t['oh_MEDIAN'].astype(float)
oh[oh < 0] = np.nan
panels = [
    ('logM',mass,7,12,1,r'$\log(M_*/M_\odot)$'),
    ('logSFR',sfr,-3,2.5,1,r'$\log(\mathrm{SFR}/[M_\odot\,\mathrm{yr}^{-1}])$'),
    ('logsSFR',ssfr,-13,-8,1,r'$\log(\mathrm{sSFR}/\mathrm{yr}^{-1})$'),
    ('logSigmaSFR',sigma,-5,1,1,r'$\log(\Sigma_{\mathrm{SFR}}/[M_\odot\,\mathrm{yr}^{-1}\,\mathrm{kpc}^{-2}])$'),
    ('OH',oh,7.5,9.5,.5,r'$12+\log(\mathrm{O/H})$')]
plt.rcParams.update({'font.family':'STIXGeneral','mathtext.fontset':'stix',
                     'font.size':19,'axes.linewidth':1.6,'axes.grid':False})
fig=plt.figure(figsize=(15,8.2))
grid=fig.add_gridspec(2,6,left=.091,right=.981,top=.974,bottom=.113,wspace=.28,hspace=.36)
axes=[fig.add_subplot(grid[0,:3]),fig.add_subplot(grid[0,3:]),
      *[fig.add_subplot(grid[1,i:i+2]) for i in (0,2,4)]]
tables=[]
for i,(ax,(name,x,lo,hi,step,label)) in enumerate(zip(axes,panels)):
    edges=np.arange(round(lo*10),round(hi*10)+1)/10
    valid=np.isfinite(x)
    n,k=[np.histogram(x[mask & valid],edges)[0] for mask in (den,num)]
    c=(edges[1:]+edges[:-1])/2
    with np.errstate(invalid='ignore',divide='ignore'):
        f=k/n
        err=np.sqrt(f*(1-f)/n)
    tables.append(pd.DataFrame(dict(quantity=name,left=edges[:-1],right=edges[1:],
                                    center=c,before=n,after=k,fraction=f,stderr=err)))
    print(name,'valid',sum(den&valid),sum(num&valid),'plotted',n.sum(),k.sum(),
          'small bins',n[(n>0)&(n<30)])
    ax.plot(c,np.where(n>=30,f,np.nan),color='black',lw=1.12)
    for m,face in [(n>=30,'black'),((n>0)&(n<30),'white')]:
        ax.errorbar(c[m],f[m],yerr=err[m],fmt='o',ms=3.6,mfc=face,color='black',
                    elinewidth=.85,capsize=1.6,capthick=.85)
    ax.set(xlim=(lo,hi),ylim=(-.025,1.045))
    ax.set_xlabel(label,fontsize=21,labelpad=4)
    ax.yaxis.set_major_locator(MultipleLocator(.2))
    ax.yaxis.set_minor_locator(MultipleLocator(.05))
    ax.xaxis.set_major_locator(MultipleLocator(step))
    ax.xaxis.set_minor_locator(MultipleLocator(step/5))
    ax.tick_params(direction='in',which='both',top=True,right=True,labelleft=i in (0,2),pad=6)
    ax.tick_params(which='major',length=7,width=1.5)
    ax.tick_params(which='minor',length=3.5,width=1)
fig.supylabel(r'$N(L_{6731}>10^{39}\,\mathrm{erg\,s^{-1}})\,/\,N$',fontsize=25,x=.009,y=.54)
pd.concat(tables,ignore_index=True).to_csv(out/'completeness.csv',index=False)
for ext in ('png','pdf'):
    fig.savefig(out/f'completeness.{ext}',dpi=220)
