"""Equal weight per local bin. Bootstrap galaxies within fixed bins."""
import numpy as np
import pandas as pd
from astropy.io import fits
from sii_fit_v3 import ratio,logn

def plateau(out,d,key='ssfr'):
    assert key in ('ssfr','OH')
    metal=key=='OH'
    hinge=np.maximum if metal else np.minimum
    t=d.query("parameter==@key and sample=='local' and status=='ok'").sort_values('x')
    x=t.x.to_numpy()
    y=np.log10(t['ne'].to_numpy())
    def solve(x,y):
        k=np.arange(x[1],x[-2],.0005) if metal else np.arange(x[2],x[-3],.002)
        a=hinge(x[None,:]-k[:,None],0)
        u=a-a.mean(axis=1,keepdims=True)
        slope=np.maximum(0,(u@y)/(u*u).sum(axis=1))
        b=y.mean()-slope*a.mean(axis=1)
        i=np.argmin(((y-b[:,None]-slope[:,None]*a)**2).sum(axis=1))
        return k[i],slope[i],b[i]

    s=fits.getdata(out/'dr7_stack_input.fits')
    m,r,a,b=[s[c].astype(float) for c in ('sm_MEDIAN','sfr_MEDIAN','SII_6717_FLUX','SII_6731_FLUX')]
    z=s['oh_MEDIAN'].astype(float) if metal else r-m
    rng=np.random.default_rng(6731)
    xs,ys=[],[]
    for row in t.itertuples():
        ids=np.flatnonzero((z>=row.left)&(z<row.right))
        assert len(ids)==row.N and np.isclose(a[ids].sum()/b[ids].sum(),row.R)
        xx,rr=[],[]
        for _ in range(20):
            ix=rng.choice(ids,(25,len(ids)))
            xx.extend(np.median(z[ix],axis=1))
            rr.extend(a[ix].sum(axis=1)/b[ix].sum(axis=1))
        xs.append(xx)
        ys.append(np.interp(rr,ratio[::-1],logn[::-1],left=np.nan,right=np.nan))
    assert np.isfinite(ys).all()
    boot=np.array([solve(i,j) for i,j in zip(np.array(xs).T,np.array(ys).T)])
    k,l,b=solve(x,y)
    row=dict(parameter=key,model='plateau_rise' if metal else 'rise_plateau',x_min=x.min(),x_max=x.max(),
             n_bins=len(t),break_x=k,slope=l,plateau=b,slope_low=0 if metal else l,
             slope_high=l if metal else 0,bin_min=t.left.min(),bin_max=t.right.max())
    for name,v in zip(['break_x','slope','plateau'],boot.T):
        for p in (16,50,84):
            row[f'{name}_p{p}']=np.percentile(v,p)
    grid=np.sort(np.r_[np.linspace(t.left.min(),t.right.max(),441),k,x.min(),x.max()])
    pred=boot[:,2,None]+boot[:,1,None]*hinge(grid-boot[:,0,None],0)
    lo,hi=np.percentile(pred,[16,84],axis=0)
    return row,np.vstack([grid,lo,b+l*hinge(grid-k,0),hi])
