"""Inspect the exact two DR4 mean stacks used in the fixed-mass redshift fit."""
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator
import pandas as pd
import numpy as np
from physical_samples_v3 import root,j
from sii_pixels_v3 import extract_pixels,wave
from sii_fit_v3 import fit,line_design

src=root/'sii_stacks_v3'
trial='--trial-93-z3' in sys.argv
base=src/('fixed_mass_z_93_97_z3' if trial else 'fixed_mass_z')
helium='--hei' in sys.argv
wide=helium or '--wide' in sys.argv
if wide:
    assert not trial and '--without-26189' not in sys.argv
    base=src/('fixed_mass_z_wide_hei' if helium else 'fixed_mass_z_wide')
    from sii_pixels_v3 import wide_wave as wave
stats=pd.read_csv(base/'density_results.csv').set_index('bin_index')
files=pd.read_csv(src/'dr4_inputs.csv').set_index('id').file
paths={p.name:p for p in (root.parent/'data/data_JADES/JADES_DR4/JADES_DR4_full_spectra').glob('*/*x1d.fits')}
obs={row['Unique_ID']:row for row in j}
suffix = '_without_26189' if '--without-26189' in sys.argv else ''
if wide:
    suffix='_wide_hei' if helium else '_wide'
elif trial:
    assert not suffix
    suffix='_93_97_z3'
elif suffix:
    excluded='goods-n-mediumjwst_26189'
    original=base
    base=original/'without_26189'
    base.mkdir(exist_ok=True)
    for i in (1,2):
        with np.load(original/f'stack_{i}.npz') as data:
            mask=data['ids']!=excluded
            assert (~mask).sum()==(i==1)
            ids=data['ids'][mask]
            flux=data['flux'][mask]
            mean=np.nanmean(flux,axis=0)
            np.savez(base/f'stack_{i}.npz',ids=ids,flux=flux,mean=mean,wave=wave)
            if i==1:
                test=pd.read_csv(original/'leave_one_out.csv').set_index('excluded_id').loc[excluded]
                stats.loc[i,['R','ne','z_median']]=[test.ratio,test['ne'],np.median([obs[k]['z_Spec'] for k in ids])]
            else:
                np.testing.assert_allclose(mean,data['mean'])
            print(i,len(ids),stats.loc[i,['R','ne','z_median']])
plt.rcParams.update({'font.family':'STIXGeneral','mathtext.fontset':'stix','font.size':16,'axes.linewidth':1.4})
fig,axes=plt.subplots(2,2,figsize=(13,6.4),sharex=True,gridspec_kw=dict(height_ratios=[3.2,1],hspace=.03,wspace=.22))
fig.subplots_adjust(left=.104,right=.98,bottom=.16,top=.86)
centers=np.array([6718.29,6732.68])
for i,color in enumerate(['#D98200','#DC143C'],1):
    ax,res=axes[:,i-1]
    z=np.load(base/f'stack_{i}.npz')
    y=z['mean']
    count=np.isfinite(z['flux']).sum(0)
    var=np.zeros_like(y)
    for key,v in zip(z['ids'],z['flux']):
        f,T=extract_pixels(paths[files[key]],obs[key],wave)
        np.testing.assert_allclose(f,v,equal_nan=True)
        var+=(T*T).sum(axis=1)
    err=np.sqrt(var)/count
    R,shift,w=fit(wave,y,helium=helium)[:3]
    t=stats.loc[i]
    assert np.isclose(t.R,R)
    def design(x):
        return line_design(x,shift,w,helium=helium)
    coeff=np.linalg.lstsq(design(wave),y,rcond=None)[0]
    model=design(wave)@coeff
    residual=y-model
    fine=np.linspace(wave.min(),wave.max(),1000)
    ax.step(wave,y,where='mid',color='#232323',lw=1.6,label='Mean stack')
    ax.fill_between(wave,y-err,y+err,step='mid',color='0.6',alpha=.32,lw=0,label=r'$\pm1\sigma$')
    ax.plot(fine,design(fine)@coeff,color=color,lw=2.4,label='Doublet fit')
    ax.plot(fine,design(fine)[:,-2:]@coeff[-2:],ls='--',color='#436989',lw=1.5,label='Continuum')
    ax.text(.04,.94,rf'$z_{{\rm med}}={t.z_median:.2f}$'+'\n'+rf'$N={len(z["ids"])}$',transform=ax.transAxes,va='top')
    ax.text(.96,.94,rf'$R_{{[\mathrm{{S\,II}}]}}={R:.2f}$',transform=ax.transAxes,ha='right',va='top')
    if helium:
        ax.text(6680,.65,'He I',transform=ax.get_xaxis_transform(),ha='center',color='#436989')
    res.axhline(0,color=color,lw=1.3)
    res.step(wave,residual/err,where='mid',color='#222222',lw=1.3)
    res.axhspan(-1,1,color='0.9',zorder=-2)
    res.set_ylim(min(-3.1, np.min(residual/err)-.25),max(5.1,np.max(residual/err)+.25))
    res.set_yticks([-2,0,2,4])
    for a in [ax,res]:
        for line in (np.r_[centers,6680.] if helium else centers):
            a.axvline(line,color='#788590',ls=':',lw=1.25,zorder=0)
        a.tick_params(direction='in',which='both',top=True,right=True)
        a.xaxis.set_minor_locator(AutoMinorLocator())
        a.yaxis.set_minor_locator(AutoMinorLocator())
        a.set_xlim(wave[0]-.5,wave[-1]+.5)
        a.set_xticks(np.arange(6660,6800,30) if wide else np.arange(6680,6761,20))
    print(i,shift,w,count.min(),max(abs(residual/err)),wave[np.argmax(abs(residual/err))])
    pd.DataFrame(dict(wave=wave,flux=y,err=err,model=model,residual=residual,N=count)).to_csv(base/f'spectrum_{i}.csv',index=False)
axes[0,0].set_ylabel(r'$f_{\lambda,\mathrm{rest}}\ (10^{-19}\,\mathrm{erg\,s^{-1}\,cm^{-2}\,\AA^{-1}})$')
axes[1,0].set_ylabel(r'Residual / $\sigma$',fontsize=14)
fig.supxlabel(r'Rest-frame wavelength ($\mathrm{\AA}$)',fontsize=20,y=.025)
h,l=axes[0,0].get_legend_handles_labels()
fig.legend([h[0],h[1],h[2],axes[0,1].lines[1],h[3]],['Mean stack',l[1],'Fit ($z\\sim2$)','Fit ($z\\sim4$)','Continuum'],loc='upper center',ncol=5,frameon=False)
for ext in ['png','pdf']:
    fig.savefig(root/'figure'/f'sii_z_stacks_v3{suffix}.{ext}',dpi=200)

# Diagnostic overlay on the same rest-frame flux scale as the arithmetic mean.
from matplotlib.lines import Line2D
from sii_fit_v3 import ratio, logn
fig.legends[0].remove()
rows=[]
for i,ax in enumerate(axes[0],1):
    z=np.load(base/f'stack_{i}.npz')
    flux=z['flux']
    for k,(key,f) in enumerate(zip(z['ids'],flux)):
        ax.step(wave,f,where='mid',color='#546d80',alpha=.25,lw=1.15,zorder=.6)
        R=fit(wave,np.nanmean(np.delete(flux,k,axis=0),axis=0),helium=helium)[0]
        ne=10**np.interp(R,ratio[::-1],logn[::-1],left=np.nan,right=np.nan)
        rows.append([i,key,R,ne,ne-stats.loc[i,'ne']])
    span=np.nanmax(flux)-np.nanmin(flux)
    ax.set_ylim(np.nanmin(flux)-.04*span,np.nanmax(flux)+.2*span)
handles=[Line2D([],[],color='#546d80',alpha=.5),h[0],h[1],h[2],axes[0,1].lines[1],h[3]]
fig.legend(handles,['Individual',l[0],l[1],r'Fit ($z\sim2$)',r'Fit ($z\sim4$)',l[3]],
           loc='upper center',ncol=6,frameon=False,columnspacing=1.35,handlelength=1.6)
for ext in ['png','pdf']:
    fig.savefig(root/'figure'/f'sii_z_stacks_individual_v3{suffix}.{ext}',dpi=200)
check=pd.DataFrame(rows,columns=['bin','excluded_id','ratio','ne','delta_ne'])
check.to_csv(base/'leave_one_out.csv',index=False)
print(check.groupby('bin').ne.agg(['min','max','count']))
print(check.loc[check.delta_ne.abs().groupby(check.bin).idxmax()])
