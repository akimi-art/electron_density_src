"""Before stacking: DR7 luminosity retention and actual overlap with DR4."""
from pathlib import Path
import numpy as np
import pandas as pd
from astropy.io import fits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parents[2]/'results'
out=root/'figure'
s=fits.getdata(root/'sdss_v3/audit.fits')
t=fits.getdata(root/'fits/mpajhu_dr7_v5_2_master.fits')
assert np.array_equal(s['ROW_ID'],t['ROW_ID'])
j=fits.getdata(root/'jades_v3/selected.fits')
p=s['LZ_INPUT']&(s['Z']<fits.getheader(root/'sdss_v3/audit.fits',1)['ZMAX'])&~(s['LOG_L6731']>=43)
assert np.array_equal(p&(s['LOG_L6731']>39),s['SELECTED'])
a=t['sfr_MEDIAN'].astype(float)-t['sm_MEDIAN'].astype(float)
b=np.log10(np.where(j['SFR_hb']>0,j['SFR_hb'],np.nan))-j['logM']
b=b[np.isfinite(b)]
a1=a[s['SELECTED']]
print('ranges',a1.min(),a1.max(),b.min(),b.max(),len(b),sum((b>=-10.5)&(b< -8.5)))
edges=np.arange(-15,-4.99,.25)
x=edges[:-1]+.125
n,k,h=[np.histogram(v,edges)[0] for v in (a[p],a1,b)]
f=np.divide(k,n,out=np.full(n.shape,np.nan),where=n>0)
pd.DataFrame(dict(lo=edges[:-1],hi=edges[1:],local_before=n,local_after=k,retained=f,highz=h)).to_csv(out/'ssfr_overlap_v3.csv',index=False)
plt.rcParams.update({'font.family':'STIXGeneral','mathtext.fontset':'stix','font.size':16,'axes.linewidth':1.3})
fig,(ax,bx)=plt.subplots(2,1,figsize=(9,6),sharex=True,layout='constrained')
m=n>=30
ax.plot(x[m],f[m]*100,'o-',color='black',ms=4)
ax.plot(x[(~m)&(n>0)],f[(~m)&(n>0)]*100,'o',mfc='none',color='gray',ms=4)
ax.set(ylabel='Local retention (%)',ylim=(-4,107),yticks=[0,25,50,75,100])
ax.text(.035,.88,r'$L_{6731}>10^{39}\ \mathrm{erg\,s^{-1}}$',transform=ax.transAxes)
for data,c,label in [(k,'black',r'$z<0.183$'),(h,'firebrick',r'$0.90<z<7.09$')]:
    bx.stairs(data,edges,baseline=None,lw=2,color=c,label=label)
bx.set(yscale='log',ylim=(.7,1e5),ylabel='Galaxies per 0.25 dex',xlabel=r'$\log(\mathrm{sSFR}/\mathrm{yr}^{-1})$',xlim=(-12,-6.25))
bx.legend(frameon=False,loc='upper right')
for axis in [ax,bx]:
    axis.axvspan(-10.5,-8.5,color='#487aa1',alpha=.10)
    axis.tick_params(direction='in',top=True,right=True,length=6)
for ext in ['png','pdf']:fig.savefig(out/f'ssfr_overlap_v3.{ext}',dpi=180)
