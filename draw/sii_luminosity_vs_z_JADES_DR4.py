"""DR4 catalogue luminosities. One point per observation, no S/N cut."""
from pathlib import Path
import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.cosmology import Planck18
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator

root = Path(__file__).resolve().parents[2]
data = root/'data/data_JADES'
out = root/'results/figure'
out.mkdir(exist_ok=True, parents=True)
cat = pd.read_csv(data/'JADES_DR3/data_from_Nishigaki/jades_info.csv', float_precision='round_trip')
with fits.open(data/'JADES_DR4/catalog/Combined_DR4_external_v1.2.1.fits') as hd:
    obs = hd['Obs_info'].data
    spec = hd['R1000_5pix'].data
    assert np.array_equal(obs['Unique_ID'], spec['Unique_ID'])
    def keys(t):
        return zip(t['RA_TARG'], t['Dec_TARG'], t['NIRSpec_ID'])
    wanted = set(keys(cat))
    matched = np.array([k in wanted for k in keys(obs)])
    assert matched.sum() == len(wanted) == 848
    z = obs['z_Spec'].astype(float)
    flux = spec['S2_6732_flux'].astype(float)*1e-20
    ids = obs['Unique_ID'].copy()
valid = np.isfinite(z) & (z>0) & np.isfinite(flux) & (flux>0)
def factor(z):
    return 4*np.pi*Planck18.luminosity_distance(z).to_value('cm')**2
logL = np.full(len(z), np.nan)
logL[valid] = np.log10(factor(z[valid])*flux[valid])
sel = valid & matched
print(valid.sum(),sel.sum(),z[valid].min(),z[valid].max(),np.nanmin(logL),np.nanmax(logL))
stem='sii6731_vs_z_DR4'
pd.DataFrame(dict(Unique_ID=ids,z_Spec=z,F6731_cgs=flux,logL6731=logL,
                  Nishigaki=matched))[valid].to_csv(out/(stem+'.csv'),index=False)
plt.rcParams.update({'font.family':'STIXGeneral','mathtext.fontset':'stix','font.size':15})
for solo in [False,True]:
    fig,ax=plt.subplots(figsize=(7,6),layout='constrained')
    if not solo:
        other=valid & ~matched
        ax.scatter(z[other],logL[other],s=10,color='#798c9a',alpha=.45,lw=0,
                   label=f'Other DR4 observations ({other.sum():,})')
    ax.scatter(z[sel],logL[sel],s=15,color='#ae3228',alpha=.72,lw=0,
               label=f'Nishigaki sample ({sel.sum()})')
    zz=np.linspace(.01,7,500)
    for exponent,style in zip([-18,-19,-20],['--','-.',':']):
        yy=np.log10(factor(zz))+exponent
        ax.plot(zz,yy,style,c='#283641',lw=1.1)
        ax.text(7.04,yy[-1],rf'$10^{{{exponent}}}$',va='center',fontsize=12)
    ax.set(xlim=(0,7.65),ylim=(np.floor(np.nanmin(logL)),np.ceil(np.nanmax(logL))+.4),
           xlabel=r'Redshift $z$',ylabel=r'$\log_{10}(L_{\rm [S\,II]\,6731}\,/\,{\rm erg\,s^{-1}})$')
    ax.tick_params(which='both',direction='in',top=True,right=True)
    ax.xaxis.set_minor_locator(AutoMinorLocator())
    ax.yaxis.set_minor_locator(AutoMinorLocator())
    ax.legend(frameon=False,loc='upper left',fontsize=12)
    ax.set_title('JADES DR4   /   R1000 · 5pix',loc='left',fontsize=15)
    ax.set_title(r'Curves: $F$ [erg s$^{-1}$ cm$^{-2}$]',loc='right',fontsize=12)
    name=stem+('_Nishigaki' if solo else '')
    for ext in ['png','pdf']:
        fig.savefig(out/(name+'.'+ext),dpi=220)
    ax.axhline(39, color="#006756", lw=1.6, zorder=3)
    ax.text(7.52,39.07,"SDSS cut",ha="right",va="bottom",color="#006756",fontsize=12)
    for ext in ["png","pdf"]:
        fig.savefig(out/(name+"_SDSS_cut."+ext),dpi=220)
    plt.close(fig)
