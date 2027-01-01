import numpy as np
import pyneb as pn
from scipy.optimize import least_squares
ion=pn.Atom('S',2)
logn=np.linspace(-2,5,7001)
ratio=ion.getEmissivity(10000,10**logn,wave=6716)/ion.getEmissivity(10000,10**logn,wave=6731)
assert np.all(np.diff(ratio)<0)

def fit(x,y):
    # Variable projection: two independent line amplitudes, linear continuum.
    def solve(p):
        shift,width=p
        g=np.exp(-.5*((x[:,None]-np.array([6718.29,6732.68])-shift)/width)**2)
        design=np.column_stack((g,np.ones_like(x),x-6725))
        coeff=np.linalg.lstsq(design,y,rcond=None)[0]
        return design@coeff-y,coeff
    res=least_squares(lambda p:solve(p)[0],[0.,3.],bounds=([-6.,1.],[6.,9.]),ftol=1e-6)
    a,b=solve(res.x)[1][:2]
    return [a/b if res.success and b>0 and not res.active_mask.any() else np.nan,*res.x]

