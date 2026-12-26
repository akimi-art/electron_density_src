"""SDSS BPT before luminosity and redshift cuts, styled like JADES."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from astropy.io import fits

root = Path(__file__).resolve().parents[2]

def plot_sdss_bpt(x, y, sf):
    out = root/'results/figure'
    (out/'sample_v2').mkdir(parents=True,exist_ok=True)
    style = {'font.family':'STIXGeneral','mathtext.fontset':'stix','font.size':23,
             'axes.linewidth':1.6, 'axes.grid':False, 'xtick.minor.visible':False,
             'ytick.minor.visible':False}
    with plt.rc_context(style):
        fig,ax=plt.subplots(figsize=(6.5,6.5),layout='constrained')
        valid=np.isfinite(x)&np.isfinite(y)
        colors=['firebrick','#969696']
        for mask,c in zip([sf,~sf],colors):
            m=valid & mask
            ax.scatter(x[m],y[m],s=.75,alpha=.16,color=c,lw=0,rasterized=True)
        u=np.linspace(-2.5,.049,2000)
        ax.plot(u,.61/(u-.05)+1.3,color='black',lw=2.4)
        ax.set(xlim=(-2.5,.85),ylim=(-1.5,1.65),xticks=[-2,-1,0],
               yticks=np.arange(-1.5,1.6,.5))
        ax.yaxis.set_major_formatter(lambda v,_: f'{v:.1f}' if v in (-1,0,1) else '')
        ax.tick_params(direction='in',top=True,right=True,width=1.6,length=7,pad=7,labelsize=25)
        ax.text(.055,.055,'Selected',transform=ax.transAxes,va='bottom',ha='left',
                color=colors[0],fontsize=28,weight='bold')
        ax.set_xlabel(r'$\log([\mathrm{N\,II}]\,\lambda6584/\mathrm{H}\alpha)$',fontsize=30)
        ax.set_ylabel(r'$\log([\mathrm{O\,III}]\,\lambda5007/\mathrm{H}\beta)$',fontsize=30)
        for ext in ('png','pdf'):
            target=out/f'sdss_bpt_kauffmann03.{ext}'
            fig.savefig(target,dpi=200)
            (out/f'sample_v2/bpt_diagram_SDSS.{ext}').write_bytes(target.read_bytes())
        plt.close(fig)

if __name__=='__main__':
    with fits.open(root/'results/fits/mpajhu_dr7_v5_2_merged.fits') as hd:
        t=hd[1].data
        n,a,o,b=[t[k] for k in ('NII_6584_FLUX','H_ALPHA_FLUX','OIII_5007_FLUX','H_BETA_FLUX')]
        with np.errstate(divide='ignore',invalid='ignore'):
            x,y=np.log10(n/a),np.log10(o/b)
            sf=(n>0)&(a>0)&(o>0)&(b>0)&(x<0)&(y<.61/(x-.05)+1.3)
        plot_sdss_bpt(x,y,sf)
