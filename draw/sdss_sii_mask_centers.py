"""Compare DR7 AND-mask windows on the same matched sample."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sdss_sii_quality import root, sdss_sample, factor

out = root/'figure'
ids = ['PLATEID','MJD','FIBERID']
z,L,sel,visible,zmax,keys = sdss_sample(with_ids=True)
ref = pd.DataFrame(keys[visible],columns=ids).assign(z=z[visible],logL=L[visible],selected=sel[visible])
t = pd.read_csv(root/'sdss_sky/dtn26_sdss_sii_plate_masks.csv.gz')
g = ref.merge(t,on=ids,validate='one_to_one')
assert len(g)==len(ref)==len(t) and np.allclose(g.z_x,g.z_y,atol=1e-10,rtol=0)
g = g[g.status=='ok'].rename(columns={'z_x':'z'})
# Three pixels for 6717 followed by three for 6731, in wavelength order.
pixels = np.array([v.split(';') for v in g.AND_pixels],dtype=np.int64)
assert pixels.shape==(len(g),6) and np.array_equal(pixels.any(axis=1),g.AND)
keep = [np.ones(len(g),bool), ~pixels.any(axis=1),
        ~pixels[:,[1,4]].any(axis=1), (pixels[:,4] & (1<<23))==0]
titles = ['Original','AND · Both lines, ±1 pixel','AND · Both line centers','AND · 6731 center, BRIGHTSKY']
plt.rcParams.update({'font.family':'STIXGeneral','mathtext.fontset':'stix','font.size':18,'axes.linewidth':1.5})
zz=np.linspace(.001,.4,500)
curve=np.log10(factor(zz)*1e-17)
ylabel=r'$\log [L(\mathrm{[S\,II]}\,\lambda6731)\,/\,{\rm erg\,s^{-1}}]$'

def panel(ax,i):
    a=g[keep[i]]
    print(i+1,len(a),a.selected.sum(),(a.logL>41.2).sum(),flush=True)
    for flag,c in [(False,'#858585'),(True,'firebrick')]:
        b=a[a.selected==flag]
        ax.scatter(b.z,b.logL,s=3,alpha=.17,c=c,lw=0,rasterized=True)
    ax.axhline(39,color='black',lw=1.4)
    ax.axvline(zmax,color='black',lw=1.2)
    ax.plot(zz,curve,color='#244260',lw=1.3)
    ax.set(xlim=(0,.4),ylim=(36,42),xticks=[.05,.15,.25,.35],yticks=[37,39,41])
    ax.text(.04,.96,titles[i],transform=ax.transAxes,va='top',fontsize=17,
            bbox=dict(facecolor='white',alpha=.86,edgecolor='none',pad=2))
    ax.text(.96,.07,f'$N={len(a)}$\nSelected: {a.selected.sum()}',ha='right',transform=ax.transAxes)
    ax.tick_params(direction='in',top=True,right=True,length=7,width=1.5)

def save(fig,stem):
    for ext in ['png','pdf']:
        fig.savefig(out/f'sdss_sii_{stem}.{ext}',dpi=180)
    plt.close(fig)

fig,axes=plt.subplots(2,2,figsize=(11.4,10),sharex=True,sharey=True)
fig.subplots_adjust(left=.112,right=.985,bottom=.113,top=.985,wspace=.025,hspace=.025)
for i,ax in enumerate(axes.flat):
    panel(ax,i)
fig.supxlabel('Redshift $z$',y=.018,fontsize=25)
fig.supylabel(ylabel,x=.012,y=.55,fontsize=23)
save(fig,'and_comparison')
for i,stem in [(2,'and_centers'),(3,'and_6731_brightsky')]:
    fig,ax=plt.subplots(figsize=(6.4,5.8))
    fig.subplots_adjust(left=.195,right=.98,bottom=.185,top=.98)
    panel(ax,i)
    ax.set_xlabel('Redshift $z$',fontsize=25)
    ax.set_ylabel(ylabel,fontsize=23)
    save(fig,stem)
