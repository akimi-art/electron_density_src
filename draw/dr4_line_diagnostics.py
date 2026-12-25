"""Mazzolari+24 Eqs 5-7 and Scholtz+25 Fig 3 (Shirazi & Brinchmann 2012 Eq 1)."""
from pathlib import Path
import numpy as np
import pandas as pd
from astropy.io import fits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

root = Path(__file__).resolve().parents[2]
out = root/'results/figure'
flags = pd.read_csv(out/'dr4_agn_flags.csv', index_col='Unique_ID')
s = fits.getdata(root/'data/data_JADES/JADES_DR4/catalog/Combined_DR4_external_v1.2.1.fits','R1000_5pix')
plt.rcParams.update({'font.family':'STIXGeneral','mathtext.fontset':'stix','font.size':17})
auroral = ('O3_4363','HBaG_4340')
configs = {
    'ne3o2': ('Ne3_3869','O2_3727',*auroral),
    'o33': ('O3_5007','O3_4363',*auroral),
    'he2_n2': ('N2_6584','HBaA_6563','He2_4686','HBaB_4861'),
}
pole = -1.32/8.92
def boundary(name,x):
    if name=='ne3o2':
        return np.where(x>-.07,.48*x-.42,.2*x-.44)
    if name=='o33':
        return -1.1*x+1.47
    return -1.22+1/(8.92*x+1.32)

def measure(name,lines):
    d=flags[['z_Spec','Nishigaki','Broad','X-ray']].copy()
    cols=list(dict.fromkeys(lines))
    def read(suffix):
        return pd.DataFrame({k:s[k+suffix].astype(float) for k in cols},index=s['Unique_ID'].astype(str)).loc[d.index]
    f,e=read('_flux'),read('_flux_err')
    d=d.join(f.add_suffix('_flux')).join(e.add_suffix('_flux_err'))
    pos=(np.isfinite(f)&(f>0)).all(axis=1)
    ok=pos & (np.isfinite(e)&(e>0)).all(axis=1)
    d['positive']=pos
    d['sn3']=ok & (f/e>=3).all(axis=1)
    for axis,a,b in [('x',*lines[:2]),('y',*lines[2:])]:
        d[axis]=np.log10(f[a][pos]/f[b][pos])
        d[axis+'_err']=np.hypot(e[a]/f[a],e[b]/f[b]).where(ok)/np.log(10)
    if name=='o33':
        d['cov_xy']=-(e['O3_4363']/f['O3_4363']/np.log(10)).where(ok)**2
    domain=pos & (d.x<pole) if name=='he2_n2' else pos
    d['boundary_y']=boundary(name,d.x.where(domain))
    d['above']=(d.y>d.boundary_y).astype('boolean').where(domain)
    d.to_csv(out/f'dr4_{name}.csv')
    for sel in ['positive','sn3']:
        h=d[d[sel]]
        print(name,sel,len(h),h.Nishigaki.sum(),h[['x','y']].agg(['min','max']).values)
    return d

limits={
    'ne3o2':[(-3.3,3,-3.6,3.2),(-1.25,.85,-1.45,.65)],
    'o33':[(-2.6,3.1,-3.6,3.2),(.25,2.45,-1.45,.65)],
    'he2_n2':[(-3.3,3.1,-4.25,4.2),(-1.9,.45,-2.35,.8)]}
labels={
    'ne3o2':r'[\mathrm{Ne\,III}]\,\lambda3869\,/\,[\mathrm{O\,II}]\,\lambda3727',
    'o33':r'[\mathrm{O\,III}]\,\lambda5007\,/\,[\mathrm{O\,III}]\,\lambda4363',
    'he2_n2':r'[\mathrm{N\,II}]\,\lambda6584\,/\,\mathrm{H}\alpha',
    'he':r'\mathrm{He\,II}\,\lambda4686\,/\,\mathrm{H}\beta',
    'auroral':r'[\mathrm{O\,III}]\,\lambda4363\,/\,\mathrm{H}\gamma'}
def plot(name,group,stem,title,scale):
    he=name=='he2_n2'
    ref='Shirazi & Brinchmann (2012)' if he else 'Mazzolari+24'
    fig,axes=plt.subplots(1,2,figsize=(15,7.6))
    fig.subplots_adjust(left=.077,right=.984,bottom=.235,top=.885,wspace=.16)
    symbols=[('Broad','*',245,'Broad-line  (Maiolino+24, Juodžbalis+25'+(', Matthee+24' if stem=='all' else '')+')'),
             ('X-ray','D',84,'X-ray  (Xue+16, Luo+17)')]
    for i,(ax,sel) in enumerate(zip(axes,['positive','sn3'])):
        h=group[group[sel]]
        x0,x1,y0,y1=limits[name][i]
        assert h.x.between(x0,x1).all() and h.y.between(y0,y1).all()
        x=np.linspace(x0,pole-.001 if he else x1,3000)
        ax.plot(x,boundary(name,x),'--',color='#222222',lw=1.9,label=ref,zorder=3)
        if i:
            ax.errorbar(h.x,h.y,xerr=h.x_err,yerr=h.y_err,fmt='none',ecolor='#acbbc5',lw=.95,zorder=1)
        ax.scatter(h.x,h.y,s=(39 if i else 16)*scale**2,c='#46505a' if i else '#81878c',alpha=.82 if i else .44,lw=0)
        seen=pd.Series(False,index=h.index)
        for key,marker,size,label in symbols:
            a=h[h[key]&~seen]
            seen |= h[key]
            ax.scatter(a.x,a.y,s=size*scale**2,marker=marker,facecolor='#245883',edgecolor='white',lw=.85,zorder=5,label=label)
        ax.axis([x0,x1,y0,y1])
        ax.tick_params(which='both',direction='in',right=True,top=True,length=4)
        ax.tick_params(which='major',length=7)
        for axis in (ax.xaxis,ax.yaxis):
            axis.set_major_locator(MultipleLocator(.5 if i else 1))
            axis.set_minor_locator(MultipleLocator(.1 if i else .2))
        ax.set_xlabel(r'$\log\,('+labels[name]+')$',fontsize=20)
        ax.set_title((r'All lines at $\geq 3\sigma$' if i else 'All fluxes positive')+f'    ($N={len(h):,}$)',fontsize=18,pad=11)
        right=name=='o33'
        for u,v,word in [(.95 if right else .045,.93,'AGN side'),(.045 if right or he else .95,.065,'SF side' if he else 'SFG + AGN')]:
            ax.text(u,v,word,ha='left' if u<.5 else 'right',va='center',transform=ax.transAxes,color='#414953',fontsize=16)
    axes[0].set_ylabel(r'$\log\,('+labels['he' if he else 'auroral']+')$',fontsize=20)
    fig.suptitle(title,fontsize=21,y=.997)
    handles,legend=axes[0].get_legend_handles_labels()
    fig.legend(handles,legend,loc='lower center',bbox_to_anchor=(.5,.004),ncol=2,frameon=False,fontsize=15)
    for ext in ['png','pdf']:
        fig.savefig(out/f'dr4_{stem}_{name}.{ext}',dpi=200)
    plt.close(fig)

if __name__=='__main__':
    for name,lines in configs.items():
        d=measure(name,lines)
        plot(name,d,'all','JADES DR4',1)
        plot(name,d[d.Nishigaki],'nishigaki','Nishigaki',1.15)
