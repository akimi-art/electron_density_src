"""Same old 11 targets, gratings and redshifts across JADES releases."""
from pathlib import Path
import numpy as np
import pandas as pd
from sii_pixels_v3 import wide_wave as x,extract_pixels
from sii_fit_v3 import fit,ratio,logn,line_design

root=Path(__file__).resolve().parents[2]
src=root/'results/sii_stacks_v3'
out=src/'matched_z4'
out.mkdir(exist_ok=True)
prior=root/'results/csv/stacked_sii_ne_vs_z_fixed_mass'
data=root/'data/data_JADES'
read=lambda p:pd.read_csv(p,float_precision='round_trip')
old=read(prior/'jades_members.csv').query('bin_index==2')
j=read(root/'results/jades_v3/selected.csv')
cat=read(data/'JADES_DR3/data_from_Nishigaki/jades_info.csv')
names=read(src/'dr4_inputs.csv').set_index('id').file
paths={p.name:p for p in (data/'JADES_DR4/JADES_DR4_full_spectra').glob('*/*x1d.fits')}
rows=[]
for a in old.itertuples():
    b=j[(j.NIRSpec_ID==a.id)&(abs(j.z_DR3-a.z)<1e-7)]
    assert len(b)==1
    b=b.iloc[0]
    c=cat.iloc[int(b.DR3_ROW)]
    assert c.NIRSpec_ID==a.id and abs(c.z_spec-a.z)<1e-7
    assert max(abs(c.RA_TARG-b.RA_TARG),abs(c.Dec_TARG-b.Dec_TARG))<1e-8
    p=paths[names[b.Unique_ID]]
    assert a.grating==p.parent.name[-5:]
    rows.append([b.Unique_ID,a.z,b.z_Spec,a.grating,a.spec_file,str(p)])
members=pd.DataFrame(rows,columns='id z3 z4 grating DR3 DR4'.split())
assert members.id.nunique()==11
members.to_csv(out/'members.csv',index=False)
def density(r):
    return 10**np.interp(r,ratio[::-1],logn[::-1],left=np.nan,right=np.nan)
def measure(y):
    return fit(x,y,True)[0]

records=[]
for ztag in ['z3','z4']:
    results={}
    for tag,ext in [('DR3','EXTRACT1D'),('DR4','EXTRACT5PIX1D')]:
        flux=[]; noise=[]
        rng=np.random.default_rng(6731)
        for row in members.to_dict('records'):
            f,T=extract_pixels(row[tag],{'z_Spec':row[ztag]},x,ext)
            flux.append(f)
            noise.append(rng.normal(size=(1000,T.shape[1]))@T.T)
        flux=np.array(flux)
        num=np.isfinite(flux).sum(0)
        assert num.min()>0
        y=np.nanmean(flux,0)
        sims=y+np.sum(noise,0)/num
        err=np.std(sims,axis=0)
        r,d,w,_=fit(x,y,True)
        design=line_design(x,d,w,True)
        coeff=np.linalg.lstsq(design,y,rcond=None)[0]
        draws=np.array([measure(v) for v in sims])
        l,h=np.nanpercentile(draws,[16,84])
        records.append([ztag,tag,num.min(),r,l,h,*density([r,h,l]),np.isfinite(draws).sum(),d,w])
        print(records[-1],flush=True)
        results[tag]=flux
        pd.DataFrame(dict(wave=x,flux=y,err=err,model=design@coeff,continuum=design[:,-2:]@coeff[-2:],N=num)).to_csv(out/f'{tag}_{ztag}.csv',index=False)
        if tag=='DR4' and ztag=='z4':
            original=np.load(src/'fixed_mass_z_wide_hei/stack_2.npz')
            np.testing.assert_allclose(flux,original['flux'][[list(original['ids']).index(i) for i in members.id]])
    effect=[]
    for k,key in enumerate(members.id):
        swap=results['DR3'].copy()
        swap[k]=results['DR4'][k]
        vals=[density(measure(np.nanmean(np.delete(v,k,axis=0),0))) for v in results.values()]
        effect.append([key,density(measure(np.nanmean(swap,0))),*vals])
    pd.DataFrame(effect,columns='id replace_one_in_DR3 omit_DR3 omit_DR4'.split()).to_csv(out/f'influence_{ztag}.csv',index=False)
pd.DataFrame(records,columns='redshift spectrum min_N R R16 R84 ne ne_lo ne_hi fits shift width'.split()).to_csv(out/'summary.csv',index=False)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator
plt.rcParams.update({'font.family':'STIXGeneral','mathtext.fontset':'stix','font.size':17,'axes.linewidth':1.4})
fig,(ax,bx)=plt.subplots(1,2,figsize=(13.5,5.5))
fig.subplots_adjust(left=.078,right=.985,bottom=.18,top=.84,wspace=.25)
for tag,color in [('DR3','#245f91'),('DR4','#bd4027')]:
    a=read(out/f'{tag}_z3.csv')
    R,d,w,_=fit(x,a.flux.values,True)
    coeff=np.linalg.lstsq(line_design(x,d,w,True),a.flux.values,rcond=None)[0]
    xx=np.linspace(6650,6800,1501)
    D=line_design(xx,d,w,True)
    norm=coeff[1]*6725/6732.68
    print(tag,coeff[:2]*np.sqrt(2*np.pi)*w)
    ax.step(x,a.flux,where='mid',color=color,lw=1.15,alpha=.75)
    ax.plot(xx,D@coeff,color=color,lw=2.25,label=tag)
    bx.step(x,(a.flux-a.continuum)/norm,where='mid',color=color,lw=1.15,alpha=.7)
    bx.plot(xx,D[:,:3]@coeff[:3]/norm,color=color,lw=2.25,label=fr'{tag}   $R={R:.3f}$')
for a in (ax,bx):
    for w0 in [6718.29,6732.68]:
        a.axvline(w0,color='.6',ls=':',lw=1.2,zorder=0)
    a.tick_params(which='both',direction='in',right=True,top=True)
    a.xaxis.set_minor_locator(AutoMinorLocator())
    a.yaxis.set_minor_locator(AutoMinorLocator())
    a.set_xlabel(r'Rest-frame wavelength ($\mathrm{\AA}$)',fontsize=19)
ax.set_xlim(6650,6800)
ax.set_xticks(np.arange(6660,6800,30))
ax.set_ylabel(r'$f_{\lambda,\mathrm{rest}}\ (10^{-19}\,\mathrm{erg\,s^{-1}\,cm^{-2}\,\AA^{-1}})$')
ax.legend(loc='upper right',frameon=False)
ax.set_title('Same 11 galaxies',pad=13)
bx.set_xlim(6700,6750)
bx.set_ylim(-.4,1.66)
bx.set_title('Continuum subtracted',pad=13)
bx.set_ylabel(r'Flux density / fitted $\lambda6731$ peak')
bx.legend(loc='upper center',ncol=2,frameon=False,fontsize=15,handlelength=1.6)
for ext in ('png','pdf'):
    fig.savefig(root/'results/figure'/f'matched_z4_v3.{ext}',dpi=210)
