import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator,AutoMinorLocator
from astropy.io import fits
from physical_samples_v3 import root,panels,s,local,high

def bin_ranges(df):
    keys=['quantity','sample','bin']
    bins=pd.read_csv(root/'table/physical_bins_v3.csv',float_precision='round_trip')
    df=df.drop(columns=['left','right'],errors='ignore').merge(bins[keys+['left','right']],on=keys,validate='one_to_one',how='left')
    ids=fits.getdata(root/'sii_stacks_v3/dr7_stack_input.fits')['ROW_ID']
    keep=np.isin(s['ROW_ID'],ids)
    for i,(name,*_) in enumerate(panels):
        for tag,x in [('local',local[i][keep]),('high_z',high[i])]:
            for k,r in df[(df.quantity==name)&(df['sample']==tag)].iterrows():
                v=x[(x>=r.left)&(x<r.right)]
                assert len(v)==r.N and np.isclose(np.median(v),r['median'])
                if np.isneginf(r.left):
                    df.at[k,'left']=v.min()
                if np.isposinf(r.right):
                    df.at[k,'right']=v.max()
    return df


def draw(df,overlay=False):
    df=bin_ranges(df)
    figdir=root/'figure'
    stem='ne_physical_v3'
    if overlay:
        comp=pd.read_csv(root/'sdss_v3/completeness.csv')
        stem+='_completeness'
    plt.rcParams.update({'font.family':'STIXGeneral','mathtext.fontset':'stix','font.size':18,'axes.linewidth':1.5})
    fig=plt.figure(figsize=(15,9.4))
    grid=fig.add_gridspec(2,6,left=.076,right=.915 if overlay else .986,top=.91,bottom=.10,wspace=.32,hspace=.36)
    axes=[fig.add_subplot(grid[0,:3]),fig.add_subplot(grid[0,3:]),
          *[fig.add_subplot(grid[1,i:i+2]) for i in (0,2,4)]]
    for i,(ax,(name,*_,label)) in enumerate(zip(axes,panels)):
        data=df[df.quantity==name]
        for tag,c,m,size,legend in [('local','#202020','o',6,r'$z\sim 0$'),('high_z','#bb1836','*',16,r'$z\sim 1$–$7$')]:
            t=data[data['sample']==tag]
            good=t[t.logne.notna()]
            ax.hlines(good.logne,good.left,good.right,color=c,lw=1.4)
            for r in good.itertuples():
                low=r.lo if np.isfinite(r.lo) else r.logne
                ax.vlines(r.median,low,r.hi,color=c,lw=1.4)
                ax.plot([r.median]*2,[low,r.hi],'_',ms=8,color=c)
                if not np.isfinite(r.lo):
                    ax.annotate('',xy=(r.median,1.07),xytext=(r.median,r.logne),
                                arrowprops=dict(arrowstyle='->',color=c,lw=1.3,ls='--'))
            ax.plot(good['median'],good.logne,m,ms=size,color=c,label=legend,zorder=4)
            bad=t[t.logne.isna()]
            ax.plot(bad['median'],np.full(len(bad),.035),'x',color='#777777',ms=7,
                    transform=ax.get_xaxis_transform(),label='Outside ratio range' if i==0 and tag=='local' else None)
        ax.set_ylim(1,4.85)
        ax.set_xlabel(label,fontsize=20)
        ax.xaxis.set_major_locator(MaxNLocator(6 if i<2 else 5))
        ax.set_yticks([1,2,3,4])
        ax.tick_params(which='both',direction='in',top=True,right=not overlay,labelleft=i in (0,2))
        ax.xaxis.set_minor_locator(AutoMinorLocator())
        ax.yaxis.set_minor_locator(AutoMinorLocator())
        ax.tick_params(which='major',length=7,width=1.4)
        ax.tick_params(which='minor',length=3.5,width=1)
        if overlay:
            c=comp[comp.quantity==name]
            ax.set_xlim(ax.get_xlim())
            bg=ax.twinx()
            ax.set_zorder(bg.get_zorder()+1)
            ax.patch.set_visible(False)
            bg.set_ylim(0,1)
            bg.set_yticks([0,.25,.5,.75,1],labels=['0','','0.5','','1'])
            bg.tick_params(direction='in',colors='#427598',labelright=i in (1,4),length=6,width=1.3)
            bg.stairs(c.fraction.to_numpy(),np.r_[c.left,c.right.iloc[-1]],fill=True,color='#639ec6',alpha=.16)
            bg.stairs(c.fraction.to_numpy(),np.r_[c.left,c.right.iloc[-1]],baseline=None,color='#639ec6',alpha=.63,lw=1.4)
    if overlay:
        fig.text(.976,.51,'Local completeness',rotation=270,ha='center',va='center',fontsize=22,color='#427598')
    fig.supylabel(r'$\log(n_{\rm e}/\mathrm{cm}^{-3})$',x=.013,fontsize=24)
    h,l=axes[0].get_legend_handles_labels()
    fig.legend([h[k] for k in (0,2,1)],[l[k] for k in (0,2,1)],loc='upper center',frameon=False,ncol=3,fontsize=20)
    for ext in ('pdf','png'):
        fig.savefig(figdir/f'{stem}.{ext}',dpi=200)
    plt.close(fig)

if __name__=='__main__':
    df=pd.read_csv(root/'sii_stacks_v3/ne_physical_v3.csv')
    draw(df)
    draw(df,overlay=True)
