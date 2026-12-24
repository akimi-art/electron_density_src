"""[N II] BPT for the DR4 luminosity plot, following build_sdss_sample.py."""
from pathlib import Path
import numpy as np
import pandas as pd
from astropy.io import fits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
from matplotlib.lines import Line2D

root=Path(__file__).resolve().parents[2]
out=root/'results/figure'
d=pd.read_csv(out/'dr4_sii_selected.csv')
s=fits.getdata(root/'data/data_JADES/JADES_DR4/catalog/Combined_DR4_external_v1.2.1.fits','R1000_5pix')
cols=['N2_6584_flux','HBaA_6563_flux','O3_5007_flux','HBaB_4861_flux']
t=pd.DataFrame({k:s[k].astype(float) for k in cols},index=s['Unique_ID'].astype(str))
assert d.Unique_ID.isin(t.index).all() and d.quality_ok.all()
d=d.join(t,on='Unique_ID',validate='one_to_one')
f=d[cols].to_numpy()
ok=np.all(np.isfinite(f)&(f>0),axis=1)
x,y=np.full((2,len(d)),np.nan)
x[ok]=np.log10(f[ok,0]/f[ok,1])
y[ok]=np.log10(f[ok,2]/f[ok,3])
def ka03(u):
    return 0.61/(u-0.05)+1.30
high=ok&(x>=.05)
left=ok&(x<.05)
high[left]=y[left]>=ka03(x[left])
d['log_N2Ha']=x
d['log_O3Hb']=y
d['BPT_CLASS_Ka03']=np.where(ok,high.astype(int),3)
d['in_SDSS_axes']=ok&(x>=-2)&(x<=.5)&(abs(y)<=1.5)
d.to_csv(out/'dr4_nii_bpt.csv',index=False)
print(pd.crosstab(d.BPT_CLASS_Ka03,d.Nishigaki,margins=True))
print(d.in_SDSS_axes.sum(),np.nanmin(x),np.nanmax(x),np.nanmin(y),np.nanmax(y))
plt.rcParams.update({'font.family':'STIXGeneral','mathtext.fontset':'stix','font.size':19})
colors=['firebrick','#707070']
def draw_points(ax,mask,size,stars=None,wide=False):
    for flag,color in zip([ok&~high,high],colors):
        use=mask & flag
        ax.scatter(x[use],y[use],s=size,c=color,lw=0,alpha=.68)

    if stars is not None:
        for tentative in (False,True):
            use=mask & ok & (stars==tentative)
            if not wide:
                use &= d.in_SDSS_axes
            ax.scatter(x[use],y[use],marker='*',s=240 if size==17 else 120,
                       facecolors='white' if tentative else '#35c8ff',
                       edgecolors='#003a70',lw=1.1,zorder=5)

def legend(ax,title,stars=None,wide=False,**kwargs):
    handles=[Line2D([],[],ls='none',marker='o',ms=8,color=c) for c in colors]
    handles.append(Line2D([],[],color='black',lw=1.6))
    labels=['Star-forming side','AGN / composite side','Kauffmann+03']
    if stars is not None:
        for tentative in ([False,True] if wide else [False]):
            handles.append(Line2D([],[],ls='none',marker='*',ms=16,mec='#003a70',
                                  mfc='white' if tentative else '#35c8ff'))
            labels.append('Tentative BLR' if tentative else 'Broad-line AGN (Maiolino+24)')
    ax.legend(handles,labels,
              title=title,frameon=False,**kwargs)

def plot_sample(sample,title,stem,stars=None):
    for wide in [False,True]:
        fig,ax=plt.subplots(figsize=(10,9),layout='constrained')
        draw_points(ax,sample,17,stars,wide)
        limits=(-2.,.5,-1.5,1.5)
        if wide:
            limits=(min(-2,np.nanmin(x)-.1),max(.5,np.nanmax(x)+.1),
                    min(-1.5,np.nanmin(y)-.1),max(1.5,np.nanmax(y)+.1))
        u=np.linspace(limits[0],.04,2000)
        ax.plot(u,ka03(u),color='black',lw=2,label='Kauffmann+03')
        ax.axis(limits)
        ax.set_xlabel(r'$\log([\mathrm{N\,II}]\lambda6584/\mathrm{H}\alpha)$',fontsize=26)
        ax.set_ylabel(r'$\log([\mathrm{O\,III}]\lambda5007/\mathrm{H}\beta)$',fontsize=26)
        ax.tick_params(which='both',direction='in',top=True,right=True,length=6)
        ax.tick_params(which='major',length=10)
        for axis in (ax.xaxis,ax.yaxis):axis.set_minor_locator(MultipleLocator(.1))
        legend(ax,title,stars,wide,loc='lower left',fontsize=15)
        for ext in ['png','pdf']:
            fig.savefig(out/(stem+('_full' if wide else '')+'.'+ext),dpi=210)
        plt.close(fig)

    # Match the luminosity CDF bins. Count all classified observations before clipping.
    edges=[0,1,2,3,4,5,6,8]
    rows=[]
    fig,axs=plt.subplots(2,4,figsize=(15,8.4),sharex=True,sharey=True,layout='constrained')
    u=np.linspace(-2,.04,1200)
    for ax,lo,hi in zip(axs.flat,edges,edges[1:]):
        m=sample & (d.z_Spec>lo)&(d.z_Spec<=hi)
        n=int((m&ok).sum())
        k=int((m&high).sum())
        off=int((m&ok&~d.in_SDSS_axes).sum())
        rows.append([lo,hi,m.sum(),n-k,k,m.sum()-n,off,100*k/n])
        draw_points(ax,m,12,stars)
        ax.plot(u,ka03(u),color='black',lw=1.6,label='Kauffmann+03')
        ax.set(xlim=(-2,.5),ylim=(-1.5,1.5))
        ax.set_title(f'${lo}<z \\leq {hi}$',fontsize=19)
        ax.tick_params(which='both',direction='in',top=True,right=True,labelsize=13)
        for axis in (ax.xaxis,ax.yaxis):
            axis.set_major_locator(MultipleLocator(.5))
            axis.set_minor_locator(MultipleLocator(.1))
        ax.text(.04,.045,f'N = {n}\nAGN side: {100*k/n:.1f}%',transform=ax.transAxes,fontsize=14,va='bottom')
    summary=pd.DataFrame(rows,columns=['z_lo','z_hi','total','SF_side','AGN_side','unclassified','outside_axes','AGN_side_pct'])
    assert summary.total.sum()==sample.sum() and summary.AGN_side.sum()==(sample & high).sum()
    print(summary.to_string(index=False))
    if stars is None: summary.to_csv(out/(stem+'_zbins.csv'),index=False)
    key=axs.flat[-1]
    key.axis('off')
    legend(key,title,stars,loc='center left',bbox_to_anchor=(0,.64),fontsize=15)
    key.text(.06,.12,'N includes all classified objects,\nincluding those outside the axes.',transform=key.transAxes,fontsize=14)
    fig.supxlabel(r'$\log([\mathrm{N\,II}]\lambda6584/\mathrm{H}\alpha)$',fontsize=23)
    fig.supylabel(r'$\log([\mathrm{O\,III}]\lambda5007/\mathrm{H}\beta)$',fontsize=23)
    for ext in ('png','pdf'):
        fig.savefig(out/(stem+'_zbins.'+ext),dpi=210)
    plt.close(fig)

plot_sample(d.Nishigaki,'Nishigaki','dr4_nii_bpt_nishigaki')
plot_sample(np.ones(len(d),dtype=bool),'JADES DR4 (all)','dr4_nii_bpt_all')

matches=pd.read_csv(out/'dr4_maiolino24_matches.csv').set_index('Unique_ID')
stars=d.Unique_ID.map(matches.tentative)
plot_sample(d.Nishigaki,'Nishigaki','dr4_nishigaki_blagn',stars)
plot_sample(np.ones(len(d),dtype=bool),'JADES DR4 (all)','dr4_all_blagn',stars)
