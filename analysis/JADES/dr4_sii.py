"""DR4 individual [S II] fits. Run from project root, then use --mc."""
from pathlib import Path
import glob, sys, multiprocessing as mp
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from astropy.io import fits

base = Path('data/data_JADES')
dr4 = base/'JADES_DR4'
out = Path('results/JADES/DR4_sii_5pix')
out.mkdir(parents=True, exist_ok=True)
lines = np.array([6718.29, 6732.67])
mid = lines.mean()
names = ['F6718','F6732','dv','sigma','c0','c1']
bounds = ([-np.inf,-np.inf,-300,.3,-np.inf,-np.inf],
          [np.inf,np.inf,300,15,np.inf,np.inf])
def model(x,a,b,v,s,c,d):
    t = (x[:,None]-lines*(1+v/299792.458))/s
    return np.exp(-.5*t*t) @ [a,b]/(2.50662827463*s)+c+d*(x-mid)

def jac(x,a,b,v,s,c,d):
    t = (x[:,None]-lines*(1+v/299792.458))/s
    g = np.exp(-.5*t*t)/(2.50662827463*s)
    h = g*[a,b]/s
    return np.column_stack((g,(h*t)@(lines/299792.458),
                            (h*(t*t-1)).sum(1),np.ones_like(x),x-mid))

def solve(x,y,e,p):
    return curve_fit(model,x,y,p0=p,sigma=e,absolute_sigma=True,
                     bounds=bounds,jac=jac,x_scale='jac',max_nfev=1200 if len(sys.argv)==1 else 250)[0]

def prepare():
    cat=pd.read_csv(base/'JADES_DR3/data_from_Nishigaki/jades_info.csv',float_precision='round_trip')
    obs=fits.getdata(next((dr4/'catalog').glob('*.fits')),1)
    index={}
    for j,(ra,dec,n) in enumerate(zip(obs['RA_TARG'],obs['Dec_TARG'],obs['NIRSpec_ID'])):
        index.setdefault((ra,dec,n),[]).append(j)
    files={}
    for path in (dr4/'JADES_DR4_full_spectra').glob('*/*x1d.fits'):
        files.setdefault(path.name.split('_')[4],[]).append(path)
    rows=[]
    seen=set()
    for i,r in cat.iterrows():
        ids=index[r.RA_TARG,r.Dec_TARG,r.NIRSpec_ID]
        j=next((k for k in ids if obs['TIER'][k]==r.TIER),ids[0])
        key=f"{obs['TIER'][j]}-{int(r.NIRSpec_ID):08d}"
        z=r.z_spec
        rec=dict(row=i+1,target=key,z=z,status='no_file')
        rows.append(rec)
        if key in seen:
            rec.update(status='duplicate')
            continue
        seen.add(key)
        choices=[]
        for path in sorted(files.get(key,[])):
            rec.update(status='coverage')
            t=fits.getdata(path,'EXTRACT5PIX1D')
            x=t['WAVELENGTH']*1e4/(1+z)
            y=t['FLUX']*1e19*(1+z)
            e=t['FLUX_ERR']*1e19*(1+z)
            m=(x>=6650)&(x<=6800)&np.isfinite(y)&np.isfinite(e)&(e>0)
            x,y,e=x[m],y[m],e[m]
            if len(x)<12 or any(sum(abs(x-l)<6)<2 for l in lines): continue
            if min(sum(x<6700),sum(x>6750))<3:continue
            choices.append((np.median(e)*np.sqrt(np.median(np.diff(x))),path,x,y,e))
        if not choices:continue
        _,path,x,y,e=min(choices,key=lambda item:item[0])
        # Linear initial amplitudes, signed, at the catalogue redshift
        design=jac(x,0,0,0,3,0,0)[:,[0,1,4,5]]
        a,b,c,d=np.linalg.lstsq(design/e[:,None],y/e,rcond=None)[0]
        try:p=solve(x,y,e,[a,b,0,3,c,d])
        except (ValueError,RuntimeError):
            rec.update(status='failed')
            continue
        res=(y-model(x,*p))/e
        rec.update(zip(names,p))
        rec.update(status='fit',file=path.name,grating=path.parent.name[-5:],
                   chi2red=res@res/(len(x)-6),peak_res=max(abs(res)),
                   boundary=abs(p[2])>299 or p[3]<.31 or p[3]>14.99)
        np.savez(out/(key+'.npz'),x=x,y=y,e=e,p=p)
    df=pd.DataFrame(rows)
    print(df.status.value_counts(),flush=True)
    df.to_csv(out/'selection.csv',index=False)

def mc(item):
    i,key=item
    data=np.load(out/(key+'.npz'))
    x,y,e,p=[data[k] for k in ('x','y','e','p')]
    rng=np.random.default_rng(42+i)
    samples=[]
    for yy in rng.normal(y,e,(500,len(x))):
        try:samples.append(solve(x,yy,e,p)[:2])
        except (ValueError,RuntimeError):pass
    result=dict(target=key,n_mc=len(samples))
    if len(samples)>1:
        cov=np.cov(np.array(samples).T)
        result.update(err6718=np.sqrt(cov[0,0]),err6732=np.sqrt(cov[1,1]),cov12=cov[0,1])
    return result

if __name__=='__main__':
    if '--mc' not in sys.argv:prepare()
    else:
        df=pd.read_csv(out/'selection.csv').query("status=='fit'")
        with mp.get_context('spawn').Pool(5) as pool:
            rows=[]
            for r in pool.imap(mc,zip(df.row,df.target)):
                rows.append(r)
                if len(rows)%50==0: print(len(rows),flush=True)
            df.merge(pd.DataFrame(rows)).to_csv(out/'fits.csv',index=False)
