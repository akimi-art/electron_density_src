"""Fixed mass [9,9.5), original metallicity sample minus AGN, current DR7."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from astropy.io import fits
from scipy.interpolate import interp1d
import ne_regression_v3 as reg
root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root/'electron_density_src/analysis/SDSS'))
import stacked_sii_ne_vs_oh_v1 as oh
import stacked_sii_ne_vs_mass_sfr_ssfr_sigma_sfr_v1 as old
res=root/'results'
out=res/'legacy_agn_subset/DR3/oh_mass_9_9.5'
out.mkdir(exist_ok=True)
if '--plot-only' not in sys.argv:
    rng=np.random.default_rng(6731)
    t=fits.getdata(oh.JADES_PATH)
    t=t[t.BASE_SAMPLE&(t.N26_logM>=9)&(t.N26_logM<9.5)&(t.N26_logOH>=8.1)&(t.N26_logOH<8.5)]
    assert len(t)==22
    audit=pd.read_csv(res/'jades_v3/audit.csv').set_index(['TIER','NIRSpec_ID'])
    x=oh.WAVE_GRID
    m=(x>=6650)&(x<=6800)
    F=[];E=[];records=[]
    noise=np.zeros((1000,m.sum()))
    for r in t:
        k=(r['TIER'],r['NIRSpec_ID'])
        b=audit.loc[k]
        assert abs(b.z_DR3-r['z_Spec'])<1e-5
        assert not (b.BL_VETO or b.XR_VETO or b.BPT_CLASS!=0)
        path=root/r['SPEC_FILE']
        z=r['z_Spec']
        records.append([*k,z,r['N26_logM'],r['N26_logOH'],b.Unique_ID,str(path)])
        f,e=oh.read_rest_spectrum(path,z)
        F.append(f);E.append(e)
        s=fits.getdata(path,'EXTRACT1D')
        w=s['WAVELENGTH'].astype(float)*1e4/(1+z)
        err=s['FLUX_ERR'].astype(float)
        good=np.isfinite(w)&np.isfinite(s['FLUX'])&np.isfinite(err)&(err>0)
        a=interp1d(w[good],rng.normal(size=(1000,good.sum()))*err[good],axis=1,bounds_error=False)(x[m])
        noise+=np.where(np.isfinite(f[m]),a,0)
    j=pd.DataFrame(records,columns='tier id z mass oh uid file'.split())
    j.to_csv(out/'members.csv',index=False)
    y=np.nanmean(F,0)
    n=np.isfinite(F).sum(0)
    e=np.sqrt(np.nansum(np.square(E),0))/n
    ref=fits.getdata(res/'csv/stacked_sii_ne_vs_oh_jades_mass_9.0_9.5_oh_8.1_8.5.fits')
    np.testing.assert_allclose(y[m],ref['FLUX'][m],rtol=1e-6,atol=1e-29)
    def ratio(v):
        p=oh.fit_sii(v,e)
        return p[0]/p[1]
    R=ratio(y)
    assert np.isclose(R,1.2703382965781773)
    draws=[]
    for v in noise/n[m]:
        yy=y.copy(); yy[m]+=v
        draws.append(ratio(yy))
    rows=[dict(sample='high_z',N=len(j),x=j.oh.median(),z=j.z.median(),left=8.1,right=8.5,**old.density_summary(R,np.array(draws)))]
    s=fits.getdata(res/'sii_stacks_v3/dr7_stack_input.fits')
    for i in range(81,90):
        g=s[(s.sm_MEDIAN>=9)&(s.sm_MEDIAN<9.5)&(s.oh_MEDIAN>=i/10)&(s.oh_MEDIAN<(i+1)/10)]
        u,v=[g['SII_'+k+'_FLUX'].astype(float).sum() for k in ('6717','6731')]
        a,b=[np.linalg.norm(g['SII_'+k+'_FLUX_ERR'].astype(float)) for k in ('6717','6731')]
        draws=rng.normal(u,a,1000)/rng.normal(v,b,1000)
        rows.append(dict(sample='local',N=len(g),x=np.median(g.oh_MEDIAN),z=np.median(g.Z),left=i/10,right=(i+1)/10,**old.density_summary(u/v,draws)))
    d=pd.DataFrame(rows).assign(parameter='oh_fixed',n_mc=1000)
    d['mc_dex']=np.log10(d.ne_hi/d.ne_lo)/2
    d.to_csv(out/'points.csv',index=False)
    print(d[['x','N','ne','ne_lo','ne_hi','status']],flush=True)
    reg.limits['oh_fixed']=((8.5,9.),(8.1,9.))
    fit,band=reg.regress(d,'oh_fixed',6781)
    pd.DataFrame([fit]).to_csv(out/'fit.csv',index=False)
    np.save(out/'band.npy',band)
d=pd.read_csv(out/'points.csv')
fit=pd.read_csv(out/'fit.csv').iloc[0]
x,lo,mid,hi=np.load(out/'band.npy')
j=d.iloc[0]
plt.rcdefaults()
plt.rcParams.update({'font.family':'STIXGeneral','mathtext.fontset':'stix','font.size':26,'axes.linewidth':1.55})
fig,ax=plt.subplots(figsize=(6,6))
for mask,ls,alpha in [(x<=8.5,'--',.55),(x>=8.5,'-',1)]:
    ax.plot(x[mask],mid[mask],ls,color='steelblue',alpha=alpha,lw=1.9)
    ax.fill_between(x[mask],lo[mask],hi[mask],color='steelblue',alpha=.18*alpha,lw=0)
line=fit.intercept_p50+fit.slope_p50*(x-fit.pivot)
ax.plot(x,np.log10(j['ne'])+fit.slope_p50*(x-j.x),color='.55',lw=1.1,zorder=1)
cubic=line+3*np.log10(1+j.z)
ax.plot(x,cubic,ls=(0,(5,3)),color='#627786',lw=1.25,zorder=1)
ax.text(8.49,np.interp(8.49,x,cubic)+.07,r'$(1+z)^3$',rotation=np.degrees(np.arctan(fit.slope_p50)),transform_rotates_text=True,rotation_mode='anchor',ha='center',va='bottom',fontsize=16,color='#394f60')
for sample,marker,color,size,label in [('local','o','black',11,r'$z\sim0$'),('high_z','*','crimson',21,rf'$z\sim{j.z:.0f}$')]:
    t=d[d['sample']==sample]
    y=np.log10(t['ne'])
    ax.errorbar(t.x,y,xerr=[t.x-t.left,t.right-t.x],yerr=[y-np.log10(t.ne_lo),np.log10(t.ne_hi)-y],fmt=marker,color=color,ms=size,capsize=8,elinewidth=2,capthick=1.9,label=label,zorder=4)
ax.set(xlim=(8.1,9),ylim=(.75,3.5),xticks=[8.2,8.4,8.6,8.8,9],yticks=np.arange(1,3.51,.5),xlabel=r'$12+\log(\mathrm{O/H})$',ylabel=r'$\log(n_{\rm e}/\mathrm{cm}^{-3})$')
ax.minorticks_on()
for which,length,width in [('major',10,1.55),('minor',5,1.05)]:
    ax.tick_params(which=which,length=length,width=width,direction='in',top=True,right=True,labelsize=22,pad=6)
handles,labels=ax.get_legend_handles_labels()
ax.legend([h.lines[0] for h in handles],labels,loc='upper left',frameon=False,fontsize=16,markerscale=.78,handlelength=1.55,handletextpad=.65,labelspacing=.32,borderaxespad=.85)
fig.tight_layout()
for ext in ['png','pdf']: fig.savefig(out/f'ne_oh.{ext}',dpi=200)
