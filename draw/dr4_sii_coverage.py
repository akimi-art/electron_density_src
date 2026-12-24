"""Apply DR3 stack coverage_ok to the previous DR4 luminosity plot."""
from pathlib import Path
import numpy as np
import pandas as pd
from astropy.io import fits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parents[2]
dr=root/'data/data_JADES/JADES_DR4'
out=root/'results/figure'
d=pd.read_csv(out/'sii6731_vs_z_DR4.csv')
s=fits.getdata(dr/'catalog/Combined_DR4_external_v1.2.1.fits','R1000_5pix')
filters=dict(zip(s['Unique_ID'],s['S2_6732_filter']))
files={}
for p in (dr/'JADES_DR4_full_spectra').glob('*/*x1d.fits'):
    k=(p.name.split('_')[4],p.parent.name[-5:])
    assert k not in files
    files[k]=p
rows=[]
for uid,z in zip(d.Unique_ID,d.z_Spec):
    tier,n=uid.rsplit('_',1)
    gr=filters[uid][:5].upper()
    path=files.get((tier+'-'+n.zfill(8),gr))
    if not path:
        rows.append([gr]+[np.nan]*5)
        continue
    t=fits.getdata(path,'EXTRACT5PIX1D')
    x=t['WAVELENGTH']*1e4/(1+z)
    good=np.isfinite(t['FLUX'])
    counts=[np.sum(good&(x>lo)&(x<hi)) for lo,hi in [(6550,6575),(6705,6740),(6600,6650)]]
    good &= np.isfinite(t['FLUX_ERR'])&(t['FLUX_ERR']>0)
    side=[np.sum(good&(x>lo)&(x<hi)) for lo,hi in [(6680,6705),(6740,6765)]]
    rows.append([gr,*counts,*side])
d[['grating','ha','sii','cont','blue','red']]=rows
d['stack']=(d.ha>=2)&(d.sii>=2)&(d.cont>=3)
d['both']=d['stack']&(d.blue>=3)&(d.red>=3)
# Compute quality flags before applying the full selection.
obs=fits.getdata(dr/'catalog/Combined_DR4_external_v1.2.1.fits','Obs_info')
d['z_flag']=d.Unique_ID.map(dict(zip(obs['Unique_ID'],obs['z_Spec_flag'])))
d['secure_z']=d.z_flag.isin(['A','B','C'])
d['robust_z']=d.z_flag.isin(['A','B'])
def column(name):
    return d.Unique_ID.map(dict(zip(s['Unique_ID'],s[name])))
d['same_filter']=column('S2_6718_filter')==column('S2_6732_filter')
for line,center in [('6718',6718.29),('6732',6732.68)]:
    f=column('S2_'+line+'_flux')
    e=column('S2_'+line+'_flux_err')
    d['valid_'+line]=np.isfinite(f)&np.isfinite(e)&(e>0)
    pixels=[]
    for uid,z,setup in zip(d.Unique_ID,d.z_Spec,column('S2_'+line+'_filter')):
        tier,n=uid.rsplit('_',1)
        path=files.get((tier+'-'+n.zfill(8),setup[:5].upper()))
        if path is None:
            pixels.append(np.nan)
            continue
        t=fits.getdata(path,'EXTRACT5PIX1D')
        x=t['WAVELENGTH']*1e4/(1+z)
        ok=np.isfinite(t['FLUX'])&np.isfinite(t['FLUX_ERR'])&(t['FLUX_ERR']>0)
        pixels.append(np.sum(ok&(abs(x-center)<5)))
    d['pixels_'+line]=pixels
d['core_ok']=(d.pixels_6718>=2)&(d.pixels_6732>=2)
# The luminosity threshold and same_filter are diagnostics only.
d['quality_ok']=d[['both','secure_z','valid_6718','valid_6732','core_ok']].all(axis=1)
d.to_csv(out/'dr4_sii_coverage.csv',index=False)
selected=d[d.quality_ok]
selected.to_csv(out/'dr4_sii_selected.csv',index=False)
print(selected.groupby('Nishigaki').logL6731.agg(['size','min','max']))
print(selected[selected.logL6731>39].Nishigaki.value_counts())
def add_grid(ax):
    ax.set_axisbelow(True)
    ax.grid(True, which='major', color='#e7e7e7', linewidth=.6)

fig,axes=plt.subplots(1,3,figsize=(14,5.3),sharey=True,layout='constrained')
for ax,m,title in zip(axes,[d.index>=0,d['both'],d['quality_ok']],['Original','Wavelength coverage','All quality criteria']):
    print(title,m.sum(),sum(m&d.Nishigaki),d.logL6731[m].max())
    for flag,color,sz in [(False,'#70899e',6),(True,'#b73021',9)]:
        a=d[m&(d.Nishigaki==flag)]
        ax.scatter(a.z_Spec,a.logL6731,s=sz,c=color,alpha=.72 if flag else .4,lw=0)
    ax.axhline(39,color='black',lw=1.7)
    ax.set(xlim=(0,7.6),ylim=(37,45),xlabel='Redshift  z',xticks=range(8))
    add_grid(ax)
    ax.text(.04,.96,f'{title}\n{sum(m):,} total  /  {sum(m&d.Nishigaki)} Nishigaki',transform=ax.transAxes,va='top',fontsize=13)
    ax.tick_params(direction='in',top=True,right=True)
axes[0].set_ylabel(r'$\log [L(\mathrm{[S\,II]}\,\lambda6731)\,/\,{\rm erg\,s^{-1}}]$',fontsize=16)
axes[2].text(.96,.04,'Red: Nishigaki   /   Gray: other observations\nBlack: SDSS luminosity cut',transform=axes[2].transAxes,ha='right',fontsize=10)
for ext in ['pdf','png']:fig.savefig(out/('dr4_sii_quality_comparison.'+ext),dpi=180)

plt.close(fig)
from astropy.cosmology import Planck18
from matplotlib.ticker import MultipleLocator
def factor(z):
    return 4*np.pi*Planck18.luminosity_distance(z).to_value('cm')**2
z=selected.z_Spec
logL=selected.logL6731
sel=selected.Nishigaki
stem='dr4_sii_quality'
plt.rcParams.update({'font.family':'STIXGeneral','mathtext.fontset':'stix','font.size':15})
for solo in [False,True]:
    fig,ax=plt.subplots(figsize=(8,6.3),layout='constrained')
    if not solo:
        other=~sel
        ax.scatter(z[other],logL[other],s=11,color='#507594',alpha=.43,lw=0,
                   label=f'Other DR4 observations ({other.sum():,})')
    ax.scatter(z[sel],logL[sel],s=17,color='#c33e22',alpha=.84,lw=.24,edgecolors='white',
               label=f'Nishigaki sample ({sel.sum()})')
    zz=np.linspace(.01,7,500)
    for exponent,style in zip([-18,-19,-20],['--','-.',':']):
        yy=np.log10(factor(zz))+exponent
        ax.plot(zz,yy,style,c='#294358',lw=1.15,zorder=.8)
        ax.text(7.68,yy[-1],rf'$10^{{{exponent}}}$',va='center',ha='right',fontsize=16,color='#20394e')
    ax.set(xlim=(0,7.84),ylim=(36,42),
           xlabel=r'Redshift $z$',ylabel=r'$\log [L(\mathrm{[S\,II]}\,\lambda6731)\,/\,{\rm erg\,s^{-1}}]$')
    ax.tick_params(which='both',direction='in',top=True,right=True,pad=6)
    ax.tick_params(which='major',length=6,width=1,labelsize=16)
    ax.tick_params(which='minor',length=3,width=.7)
    for axis in (ax.xaxis,ax.yaxis):
        axis.label.set_size(21)
        axis.labelpad=8
    ax.xaxis.set_minor_locator(MultipleLocator(.2))
    add_grid(ax)
    ax.set_yticks(range(36,43))
    ax.yaxis.set_minor_locator(MultipleLocator(.2))
    handles,labels=ax.get_legend_handles_labels()
    ax.legend(handles[::-1],labels[::-1],frameon=False,loc='lower right',
              fontsize=16,markerscale=2,handlelength=1,handletextpad=.45,borderaxespad=.8)
    ax.text(.975,.35,r'$F$ [erg s$^{-1}$ cm$^{-2}$]',transform=ax.transAxes,
            ha='right',va='top',fontsize=16,color='#20394e')
    name=stem+('_Nishigaki' if solo else '')
    for ext in ['png','pdf']:
        fig.savefig(out/(name+'.'+ext),dpi=220)
    ax.axhline(39, color="black", lw=2.0, zorder=3)
    ax.text(7.68,39.055,"SDSS",ha="right",va="bottom",color="black",fontsize=16)
    for ext in ["png","pdf"]:
        fig.savefig(out/(name+"_SDSS_cut."+ext),dpi=220)
    if not solo:
        from matplotlib.lines import Line2D
        from sdss_sii_quality import sdss_sample
        zs,ls,_,visible,_=sdss_sample()
        print('SDSS overlay:',visible.sum())
        ax.scatter(zs[visible],ls[visible],s=.55,c='#858585',lw=0,
                   alpha=.065,rasterized=True,zorder=.65)
        dot=Line2D([],[],ls='',marker='o',ms=3,color='#858585')
        ax.legend(handles[::-1]+[dot],labels[::-1]+[f'SDSS ({visible.sum():,})'],
                  frameon=False,loc='lower right',fontsize=16,markerscale=2,
                  handlelength=1,handletextpad=.45,borderaxespad=.8)
        for ext in ['png','pdf']:
            fig.savefig(out/(name+'_SDSS_overlay.'+ext),dpi=220)
    plt.close(fig)
