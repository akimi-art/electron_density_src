import numpy as np
import pyneb as pn
from scipy.optimize import least_squares
ion=pn.Atom('S',2)
logn=np.linspace(-2,5,7001)
ratio=ion.getEmissivity(10000,10**logn,wave=6716)/ion.getEmissivity(10000,10**logn,wave=6731)
assert np.all(np.diff(ratio)<0)

def line_design(x,shift,width,helium=False):
    # Parameters in Angstrom at 6725 A. With He I use common velocity and
    # velocity dispersion, normalizing each Gaussian to equal integrated area.
    lines=np.array([6718.29,6732.68,6680.00] if helium else [6718.29,6732.68])
    scale=lines/6725 if helium else 1.
    g=np.exp(-.5*((x[:,None]-lines-shift*scale)/(width*scale))**2)/scale
    return np.column_stack((g,np.ones_like(x),x-6725))

def fit(x,y,helium=False):
    def solve(p):
        design=line_design(x,*p,helium=helium)
        coeff=np.linalg.lstsq(design,y,rcond=None)[0]
        return design@coeff-y,coeff
    res=least_squares(lambda p:solve(p)[0],[0.,3.],bounds=([-6.,1.],[6.,9.]),ftol=1e-6)
    coeff=solve(res.x)[1]
    a,b=coeff[:2]
    answer=[a/b if res.success and b>0 and not res.active_mask.any() else np.nan,*res.x]

    if helium:
        answer.append(coeff[2]*np.sqrt(2*np.pi)*res.x[1])
    return answer
