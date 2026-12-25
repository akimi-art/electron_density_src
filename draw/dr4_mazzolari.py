"""JADES O3Hg vs O32, Mazzolari et al. 2024 Fig. 1 and Eqs. 3–4."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
from astropy.io import fits

root = Path(__file__).resolve().parents[2]
out = root/'results/figure'
flags = pd.read_csv(out/'dr4_agn_flags.csv', index_col='Unique_ID')
methods = ['Broad','Narrow','X-ray']
d = flags[['z_Spec','Nishigaki',*methods,'N2_only']].copy()
s = fits.getdata(root/'data/data_JADES/JADES_DR4/catalog/Combined_DR4_external_v1.2.1.fits','R1000_5pix')
lines = ['O3_5007','O2_3727','O3_4363','HBaG_4340']
for suffix in ['_flux','_flux_err']:
    t = pd.DataFrame({k:s[k+suffix].astype(float) for k in lines}, index=s['Unique_ID'].astype(str)).loc[d.index]
    d = d.join(t.add_suffix(suffix))
    if suffix == '_flux':
        f = t
    else:
        e = t
positive = (np.isfinite(f)&(f>0)).all(axis=1)
valid = (np.isfinite(e)&(e>0)).all(axis=1)
d['positive'] = positive
d['sn3'] = positive & valid & (f/e>=3).all(axis=1)
for k,a,b in [('O32',*lines[:2]),('O3Hg',*lines[2:])]:
    d[k] = np.log10(f[a][positive]/f[b][positive])
    d[k+'_err'] = np.hypot(e[a]/f[a],e[b]/f[b]).where(positive & valid)/np.log(10)

def boundary(x):
    return np.where(x > .84,.55*x-.95,.1*x-.57)

d['offset_dex'] = d.O3Hg-boundary(d.O32)
d['above'] = (d.offset_dex>0).astype('boolean').where(positive)
d.to_csv(out/'dr4_mazzolari.csv')
for sel in ['positive','sn3']:
    g=d[d[sel]]
    print(sel,g[['O32','O3Hg']].quantile([0,.01,.99,1]))
    for h in [g,g[g.Nishigaki]]:
        print(len(h),h.above.sum(),h[methods+['N2_only']].sum().tolist(),h[h.above][methods].sum().tolist())

plt.rcParams.update({'font.family':'STIXGeneral','mathtext.fontset':'stix','font.size':17})
blue = '#245883'
for stem,title,group,scale in [('all','JADES DR4',d,1),('nishigaki','Nishigaki',d[d.Nishigaki],1.15)]:
    fig,axes=plt.subplots(1,2,figsize=(15,7.6))
    fig.subplots_adjust(left=.077,right=.984,bottom=.235,top=.89,wspace=.16)
    symbols=[('Broad','*',245,'Broad-line  (Maiolino+24, Juodžbalis+25'+(', Matthee+24' if stem=='all' else '')+')'),
             ('X-ray','D',84,'X-ray  (Xue+16, Luo+17)')]
    for i,(ax,sel) in enumerate(zip(axes,['positive','sn3'])):
        h=group[group[sel]]
        x0,x1,y0,y1 = (-.55,1.85,-1.45,.62) if i else (-2.85,2.55,-3.6,3.15)
        x=np.linspace(x0,x1,1500)
        ax.plot(x,boundary(x),'--',color='#222222',lw=1.9,label='Mazzolari+24',zorder=3)
        if i:
            ax.errorbar(h.O32,h.O3Hg,xerr=h.O32_err,yerr=h.O3Hg_err,fmt='none',ecolor='#b8c2c9',lw=.9,zorder=1)
        ax.scatter(h.O32,h.O3Hg,s=(39 if i else 16)*scale**2,c='#46505a' if i else '#81878c',alpha=.82 if i else .44,lw=0)
        seen=pd.Series(False,index=h.index)
        for key,marker,size,label in symbols:
            a=h[h[key]&~seen]
            seen |= h[key]
            ax.scatter(a.O32,a.O3Hg,s=size*scale**2,marker=marker,facecolor=blue,edgecolor='white',lw=.85,zorder=5,label=label)
        ax.axis([x0,x1,y0,y1])
        ax.tick_params(which='both',direction='in',right=True,top=True,length=4)
        ax.tick_params(which='major',length=7)
        for axis in (ax.xaxis,ax.yaxis):
            axis.set_major_locator(MultipleLocator(.5 if i else 1))
            axis.set_minor_locator(MultipleLocator(.1 if i else .2))
        ax.set_xlabel(r'$\log\,([\mathrm{O\,III}]\,\lambda5007\,/\,[\mathrm{O\,II}]\,\lambda3727)$',fontsize=20)
        ax.set_title(('All four fluxes positive' if not i else r'All four lines at $\geq 3\sigma$')+f'    ($N={len(h):,}$)',fontsize=18,pad=11)
        for u,v,word in [(.045,.93,'AGN-dominated'),(.95,.065,'SFG + AGN')]:
            ax.text(u,v,word,ha='left' if u<.5 else 'right',va='center',transform=ax.transAxes,color='#414953',fontsize=16)
    axes[0].set_ylabel(r'$\log\,([\mathrm{O\,III}]\,\lambda4363\,/\,\mathrm{H}\gamma)$',fontsize=20)
    fig.suptitle(title,fontsize=21,y=.997)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,.004),ncol=2,frameon=False,fontsize=15)
    for ext in ['png','pdf']:
        fig.savefig(out/f'dr4_{stem}_mazzolari.{ext}',dpi=200)
    plt.close(fig)
