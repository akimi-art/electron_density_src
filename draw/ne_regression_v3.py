"""MCMC for local stacked bins. Run after ne_mc_v3.py.
Gaussian log-density likelihood, variance mc_dex^2 + scatter^2.
Slope N(0,2^2), level at pivot or plateau N(2,2^2), scatter half-N(0,.2^2).
Rising segments require positive slopes. Uniform break between interior
bin medians, leaving >=3 bins on each side for sSFR and >=2 for OH.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import emcee

out=Path(__file__).resolve().parents[2]/'results/sii_stacks_v3'
# Fit and plot domains. None uses every local bin.
limits={'mass':((9.6,10.5),(9,10.5)), 'sfr':((-.8,1.5),(-1,1.5)),
        'ssfr':(None,(-10.5,-8.4)), 'sigma':((-2,.6),(-2,.6)), 'OH':(None,(8.5,9.3))}

def regress(d,key,seed):
    domain,display=limits[key]
    t=d[(d.parameter==key)&(d['sample']=='local')].sort_values('x')
    if domain is not None:
        t=t[t.x.between(*domain)]
    assert (t.status=='ok').all() and (t.n_mc==1000).all()
    x=t.x.to_numpy()
    y=np.log10(t['ne'].to_numpy())
    err=t.mc_dex.to_numpy()
    assert np.isfinite(err).all() and (err>0).all()
    lo,hi=domain or (x.min(),x.max())
    pivot=(lo+hi)/2
    hinge=domain is None
    if hinge:
        k=2 if key=='ssfr' else 1
        lower,upper=x[k],x[-k-1]
        clip=np.minimum if key=='ssfr' else np.maximum

    def model(p,z):
        dx=clip(z-p[:,3:4],0) if hinge else z-pivot
        return p[:,1:2]+p[:,0:1]*dx

    def posterior(p):
        slope,level,scatter=p[:,:3].T
        valid=scatter>=0
        if hinge:
            valid &= (slope>=0)&(p[:,3]>lower)&(p[:,3]<upper)
        variance=err**2+scatter[:,None]**2
        prior=(slope/2)**2+((level-2)/2)**2+(scatter/.2)**2
        dev=((y-model(p,x))**2/variance+np.log(variance)).sum(axis=1)
        return np.where(valid,-.5*(dev+prior),-np.inf)

    chains=[]
    taus=[]
    acc=[]
    burn=1500
    for run in range(2):
        rng=np.random.default_rng(seed+run)
        start=rng.normal([.4,2,.045],[.2,.12,.02],(32,3))
        start[:,2]=abs(start[:,2])
        if hinge:
            start[:,0]=abs(start[:,0])*(5 if key=='OH' else 1)
            start=np.c_[start,rng.uniform(lower,upper,32)]
        sampler=emcee.EnsembleSampler(32,start.shape[1],posterior,vectorize=True)
        sampler.random_state=np.random.RandomState(seed+run).get_state()
        sampler.run_mcmc(start,7500)
        tau=sampler.get_autocorr_time(discard=burn,tol=0).max()
        for _ in range(4):
            if sampler.iteration-burn>=50*tau: break
            sampler.run_mcmc(None,4000)
            tau=sampler.get_autocorr_time(discard=burn,tol=0).max()
        assert sampler.iteration-burn>=50*tau
        chains.append(sampler.get_chain(discard=burn,flat=True))
        taus.append(tau)
        acc.append(sampler.acceptance_fraction.mean())
    p=np.vstack(chains)
    gap=np.max(abs(np.median(chains[0],axis=0)-np.median(chains[1],axis=0))/np.std(p,axis=0))
    row=dict(parameter=key,model={'ssfr':'rise_plateau','OH':'plateau_rise'}.get(key,'linear'),
             n_bins=len(t),x_min=lo,x_max=hi,pivot=np.nan if hinge else pivot,
             max_tau=max(taus),acceptance=np.mean(acc),median_gap_sd=gap,
             min_steps_after_burn=min(len(c)//32 for c in chains))
    if hinge: row.update(break_min=lower,break_max=upper)
    names=['slope','plateau' if hinge else 'intercept','intrinsic_scatter','break_x']
    for name,v in zip(names,p.T):
        for q,value in zip((16,50,84),np.percentile(v,[16,50,84])):
            row[f'{name}_p{q}']=value
    grid=np.unique(np.r_[np.linspace(*display,301),lo,hi])
    # Pointwise credible interval for the regression mean, without prediction noise.
    band=np.column_stack([np.percentile(model(p,z),[16,50,84]) for z in grid])
    print(key,len(t),row['slope_p50'],row.get('break_x_p50'),max(taus),gap,flush=True)
    return row,np.vstack([grid,band])

if __name__=='__main__':
    data=pd.read_csv(out/'manual_bins_mc.csv')
    rows,bands=[],{}
    for i,key in enumerate(limits):
        row,bands[key]=regress(data,key,6731+i*10)
        rows.append(row)
    pd.DataFrame(rows).to_csv(out/'manual_trends_mcmc.csv',index=False)
    np.savez(out/'manual_bands_mcmc.npz',**bands)
