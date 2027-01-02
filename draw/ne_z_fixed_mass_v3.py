"""DR7 and DR4, 9.5 <= log M < 9.9. Run after stack_sii_v3.py."""
import argparse
import json
import emcee
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.container import ErrorbarContainer
from physical_samples_v3 import root,j,fits
from sii_pixels_v3 import wave,extract_pixels
from sii_fit_v3 import fit,ratio,logn

parser=argparse.ArgumentParser()
parser.add_argument('--trial-93',choices=['z3','equal','balanced'],help='9.3 <= log M < 9.7, split by z=3, equal counts or precision scan')
parser.add_argument('--wide',action='store_true',help='6650-6800 A for the original mass selection')
parser.add_argument('--hei',action='store_true',help='Fit He I 6680 and both [S II] lines on wide grid')
parser.add_argument('--current-legacy',action='store_true')
parser.add_argument('--legacy-agn',choices=['DR3','DR4'])
args=parser.parse_args()
if args.hei: args.wide=True
trial=args.trial_93
if args.wide:
    if trial: parser.error('--wide uses 9.5–9.9 only')
    from sii_pixels_v3 import wide_wave as wave
mass_lo,mass_hi=(9.3,9.7) if trial else (9.5,9.9)
suffix=f'_93_97_{trial}' if trial else ''
if args.wide: suffix='_wide_hei' if args.hei else '_wide'
src=root/'sii_stacks_v3'
OUT=src/('fixed_mass_z'+suffix)
OUT.mkdir(exist_ok=True)
FIG=root/('figure/ne_z_fixed_mass_v3'+suffix)
if args.legacy_agn:
    if trial or args.wide or args.current_legacy: parser.error('Use --legacy-agn alone')
    OUT=root/'legacy_agn_subset'/args.legacy_agn
    FIG=OUT/'ne_z'
    result=pd.read_csv(OUT/'density_results.csv')
elif args.current_legacy:
    if trial or args.wide: parser.error('Use --current-legacy alone')
    OUT=src/'current_legacy_DR4'
    FIG=root/'figure/ne_z_current_legacy'
    result=pd.read_csv(OUT/'density_results.csv')
else:
    s=fits.getdata(src/'dr7_stack_input.fits')
    def select(m):
        return np.flatnonzero((m>=mass_lo)&(m<mass_hi))
    idx=select(j['logM'].astype(float))
    idx=idx[np.argsort(j['z_Spec'][idx],kind='stable')]
    split=np.searchsorted(j['z_Spec'][idx],3.) if trial=='z3' else (len(idx)+1)//2
    if trial=='balanced':
        scan=pd.read_csv(src/'fixed_mass_z_93_97_z3/split_scan.csv')
        assert set(scan.n1)==set(range(1,len(idx)))
        best=scan[scan.eligible].nsmallest(1,'imbalance').iloc[0]
        split=int(best.n1)
        from sii_z_precision_v3 import noise,t
        assert np.array_equal(t.id.to_numpy(),j['Unique_ID'][idx].astype(str))
        best.to_frame().T.to_csv(OUT/'selection.csv',index=False)
    groups=[select(s['sm_MEDIAN'].astype(float)),idx[:split],idx[split:]]
    paths={p.name:p for p in (root.parent/'data/data_JADES/JADES_DR4/JADES_DR4_full_spectra').glob('*/*x1d.fits')}
    names=pd.read_csv(src/'dr4_inputs.csv').set_index('id').file
    rng=np.random.default_rng(6731)
    n=1000
    rows=[]
    for i,m in enumerate(groups):
        loc=i==0
        z=s['Z'][m].astype(float) if loc else j['z_Spec'][m].astype(float)
        mass=s['sm_MEDIAN'][m].astype(float) if loc else j['logM'][m].astype(float)
        ids=s['ROW_ID'][m].astype(int) if loc else j['Unique_ID'][m].astype(str)
        assert len(set(ids))==len(ids)
        pd.DataFrame(dict(id=ids,z=z,logM=mass)).to_csv(OUT/f'members_{i}.csv',index=False)
        if not loc:
            spectra,cov=[],[]
            for row in j[m]:
                f,T=extract_pixels(paths[names[row['Unique_ID']]],row,wave)
                spectra.append(f)
                cov.append(T@T.T)
            spectra,cov=np.array(spectra),np.array(cov)
            np.savez(OUT/f'stack_{i}.npz',wave=wave,flux=spectra,ids=ids,mean=np.nanmean(spectra,axis=0))
        if loc:
            # Sums of independent Gaussian variables are Gaussian.
            u,v=[s['SII_'+line+'_FLUX'][m].astype(float) for line in ('6717','6731')]
            a,b=[np.linalg.norm(s['SII_'+line+'_FLUX_ERR'][m].astype(float)) for line in ('6717','6731')]
            val=u.sum()/v.sum()
            draws=rng.normal(u.sum(),a,n)/rng.normal(v.sum(),b,n)
        else:
            y=np.nanmean(spectra,axis=0)
            count=np.isfinite(spectra).sum(0)
            assert count.min()>0
            # Propagate native noise through overlap integration and the mean.
            C=cov.sum(0)/np.outer(count,count)
            vals,V=np.linalg.eigh(C)
            assert vals.min()>-1e-10*vals.max()
            simulated=y+(rng.normal(size=(n,len(y)))*np.sqrt(vals.clip(min=0)))@V.T
            if trial=='balanced':
                sl=slice(None,split) if i==1 else slice(split,None)
                simulated=y+noise[sl].sum(axis=0)/count
            best_fit=fit(wave,y,helium=args.hei)
            trials=np.array([fit(wave,f,helium=args.hei) for f in simulated])
            val,draws=best_fit[0],trials[:,0]
    
        r16,r84=np.nanpercentile(draws,[16,84])
        logvals=np.interp([val,r84,r16],ratio[::-1],logn[::-1],left=np.nan,right=np.nan)
        assert np.isfinite(logvals).all()
        if trial=='balanced' and not loc:
            assert np.isclose((logvals[2]-logvals[1])/2,best[f'e{i}'])
        row=dict(sample='local' if loc else 'high-z',bin_index=i,N=len(m),mass_median=np.median(mass),
                 z_median=np.median(z),bin_lo=z.min(),bin_hi=z.max(),R=val,R16=r16,R84=r84,
                 nfit=np.isfinite(draws).sum(),n_in_grid=((draws>=ratio[-1])&(draws<=ratio[0])).sum(),
                 status='ok')
        for k,v in zip(['ne','ne_lo','ne_hi'],logvals):
            row['log_'+k]=v
            row[k]=10**v
        if not loc and args.hei:
            q16,q84=np.nanpercentile(trials[:,3],[16,84])
            row.update(HeI_1e19=best_fit[3],HeI_p16=q16,HeI_p84=q84)
        rows.append(row)
    result=pd.DataFrame(rows)
    result.to_csv(OUT/'density_results.csv',index=False)
    print(result.to_string(index=False),flush=True)
plt.rcParams.update({'font.family':'STIXGeneral','mathtext.fontset':'stix','font.size':26,
    'axes.linewidth':2,'xtick.major.size':10,'ytick.major.size':10,'xtick.major.width':1.55,
    'ytick.major.width':1.55,'xtick.minor.visible':True,'ytick.minor.visible':True,
    'xtick.minor.size':5,'ytick.minor.size':5,
    'xtick.minor.width':1.05,'ytick.minor.width':1.05})
orange='#D98200'
crimson='crimson'
def symbol_legend(ax, fontsize):
    """Show only the data marker for measurements; preserve model line styles."""
    handles, labels = ax.get_legend_handles_labels()
    handles = [handle.lines[0] if isinstance(handle, ErrorbarContainer) else handle
               for handle in handles]
    ax.legend(handles, labels, fontsize=fontsize, loc='upper left', frameon=False,
              numpoints=1, markerscale=.78, labelspacing=.32, handlelength=1.55,
              handletextpad=.65, borderaxespad=.85)


def fit_and_plot(result):
    """MCMC in log density with asymmetric Gaussian measurement errors.

    Uniform priors: -2 < log10(c / cm^-3) < 6, -10 < p < 10.
    Redshift bars describe sample ranges; medians are fixed covariates.
    The grey band is the pointwise 68% credible interval of the mean relation.
    """
    data = result[result.status == 'ok']
    if len(data) < 3:
        raise ValueError('At least three constrained measurements are required')
    z = data.z_median.to_numpy()
    x = np.log10(1 + z)
    y = data.log_ne.to_numpy()
    lower = (data.log_ne-data.log_ne_lo).to_numpy()
    upper = (data.log_ne_hi-data.log_ne).to_numpy()
    if np.any(lower <= 0) or np.any(upper <= 0):
        raise ValueError('Measurement errors must be positive')

    def log_prob(theta):
        a, power = theta
        if not (-2 < a < 6 and -10 < power < 10):
            return -np.inf
        residual = a + power*x - y
        sigma = np.where(residual < 0, lower, upper)
        # Split-normal normalization is constant with respect to theta.
        return -0.5*np.sum((residual/sigma)**2)

    rng = np.random.default_rng(6731)
    power, a = np.polyfit(x, y, 1)
    sampler = emcee.EnsembleSampler(32, 2, log_prob)
    sampler.random_state = np.random.RandomState(6731).get_state()
    sampler.run_mcmc(np.array([a, power]) + rng.normal(0, 0.01, (32, 2)), 12000, progress=False)
    burn = 3000
    tau = sampler.get_autocorr_time(discard=burn)
    if np.any((12000-burn) < 50*tau):
        raise RuntimeError('MCMC chain is too short relative to autocorrelation time')
    chain = sampler.get_chain(discard=burn, flat=True)
    np.savez_compressed(OUT/'mcmc_chain.npz', chain=sampler.get_chain(), burn_in=burn,
                        parameter_names=np.array(['log10_c', 'p']))
    summaries = {}
    for name, values in [('log10_c', chain[:, 0]), ('c', 10**chain[:, 0]), ('p', chain[:, 1])]:
        low, median, high = np.percentile(values, [16, 50, 84])
        summaries[name] = dict(median=float(median), lower_16=float(low), upper_84=float(high),
                               minus=float(median-low), plus=float(high-median))
    summaries['diagnostics'] = dict(walkers=32, steps=12000, burn_in=burn,
                                    autocorrelation_time=tau.tolist(),
                                    effective_sample_size=(len(chain)/tau).tolist(),
                                    mean_acceptance_fraction=float(sampler.acceptance_fraction.mean()))
    summaries['method'] = dict(model='log10(ne) = log10(c) + p*log10(1+z)',
        likelihood='split normal in log10(ne); independent measurements; fixed z medians',
        priors='uniform log10(c) in (-2, 6), p in (-10, 10)',
        band='pointwise 16th-84th percentiles of mean relation; no intrinsic scatter')
    (OUT/'mcmc_fit.json').write_text(json.dumps(summaries, indent=2)+'\n')
    grid = np.linspace(0, max(data.bin_hi)*1.06, 300)
    prediction = chain[::20, 0, None] + chain[::20, 1, None]*np.log10(1+grid)
    low, median, high = np.percentile(prediction, [16, 50, 84], axis=0)
    pd.DataFrame(dict(z=grid, log_ne_p16=low, log_ne_median=median, log_ne_p84=high)).to_csv(OUT/'mcmc_curve.csv', index=False)
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.fill_between(grid, low, high, color='0.8', alpha=0.7, linewidth=0)
    # A single curve evaluated at the posterior median parameters.
    ax.plot(grid, summaries['log10_c']['median']+summaries['p']['median']*np.log10(1+grid),
            color='#383838', lw=1.5,
            label=fr'$n_{{\rm e}}={summaries["c"]["median"]:.1f}(1+z)^{{{summaries["p"]["median"]:.2f}}}$')
    groups = [
        (data[data['sample'] == 'local'], 'o', 'black'),
        (data[(data['sample'] == 'high-z') & (data.bin_index == 1)], '*', orange),
        (data[(data['sample'] == 'high-z') & (data.bin_index == 2)], '*', crimson),
    ]
    for sub, marker, color in groups:
        label = rf'$z\sim {sub.z_median.iloc[0]:.0f}$'
        ax.errorbar(sub.z_median, sub.log_ne,
                    xerr=np.vstack([sub.z_median-sub.bin_lo, sub.bin_hi-sub.z_median]),
                    yerr=np.vstack([sub.log_ne-sub.log_ne_lo, sub.log_ne_hi-sub.log_ne]),
                    fmt=marker, color=color, capsize=8, capthick=1.9, elinewidth=2, ms=11 if marker == 'o' else 21, label=label, zorder=3)
    ax.set_xlabel(r'Redshift $z$')
    ax.set_ylabel(r'$\log(n_{\rm e}/{\rm cm}^{-3})$')
    ax.set_xlim(-.18, max(data.bin_hi)*1.06)
    ax.set_ylim(min(1.45,y.min()-.18),max(3.22,high.max()+.12))
    for spine in ax.spines.values():
        spine.set_linewidth(1.55)
    ax.tick_params(which='both', direction='in', top=True, right=True, labelsize=22, pad=6)
    symbol_legend(ax, fontsize=16)
    fig.tight_layout()
    FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG.with_suffix('.png'), dpi=200)
    fig.savefig(FIG.with_suffix('.pdf'))
    # Reference curves share the fitted z=0 normalization.
    if args.legacy_agn == 'DR3':
        intercept = summaries['log10_c']['median']
        ax.set_ylim(top=4.25)
        for power, zlabel in [(1,4.7),(2,4.8),(3,3.8)]:
            ax.plot(grid, intercept+power*np.log10(1+grid), color='#627786',
                    lw=1.25, ls=(0,(5,3)), zorder=1)
            ax.annotate(fr'$p={power}$', (zlabel,intercept+power*np.log10(1+zlabel)),
                        xytext=(0,12 if power==3 else 8), textcoords='offset points', ha='center',
                        fontsize=16, color='#394f60')
        fig.tight_layout()
        comparison=FIG.with_name(FIG.name+'_power_comparison')
        for ext in ('.png','.pdf'):
            fig.savefig(comparison.with_suffix(ext), dpi=200)
    print(summaries)

fit_and_plot(result)
