import numpy as np
from astropy.io import fits

wave = np.arange(6680.,6766.)

wide_wave = np.arange(6650.,6801.)

def extract_pixels(path,row,wave=wave,extension='EXTRACT5PIX1D'):
    t = fits.getdata(path,extension)
    scale = 1+row['z_Spec']
    x = t['WAVELENGTH'].astype(float)*1e4/scale
    use = (x>wave[0]-30)&(x<wave[-1]+35)
    x = x[use]
    y = t['FLUX'][use].astype(float)*1e19*scale
    err = t['FLUX_ERR'][use]
    assert np.all(np.diff(x)>0)
    # Pixel overlap integration. Do not interpolate across invalid pixels.
    edges = (x[1:]+x[:-1])/2
    overlap = np.maximum(0, np.minimum(wave[:,None]+.5,edges[1:])-
                         np.maximum(wave[:,None]-.5,edges[:-1]))
    good = (np.isfinite(y)&np.isfinite(err)&(err>0))[1:-1]
    weights = overlap[:,good]
    flux = weights @ y[1:-1][good]
    flux[weights.sum(axis=1)<.999999] = np.nan
    transform = weights * (err[1:-1][good].astype(float)*1e19*scale)
    transform[~np.isfinite(flux)] = 0
    return flux, transform
