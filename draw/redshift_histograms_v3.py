"""Redshift histograms for the two final, one-row-per-galaxy samples."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator, MultipleLocator, StrMethodFormatter
import numpy as np
from astropy.io import fits

results = Path(__file__).resolve().parents[2] / 'results'
plt.rcParams.update({'font.family':'STIXGeneral', 'mathtext.fontset':'stix',
                     'font.size':20, 'axes.linewidth':1.8, 'axes.grid':False})


def draw(name, column, xmax, bins, xstep, ystep):
    folder = results / f'{name.lower()}_v3'
    with fits.open(folder/'selected.fits') as hd:
        data = hd[1].data
        z = data[column].astype(float)
        assert data['SELECTED'].all() and len(set(data['GALAXY_ID'])) == len(z)
        assert np.isfinite(z).all() and (z > 0).all()
    edges = np.linspace(0, xmax, bins+1)
    fig, ax = plt.subplots(figsize=(8, 4.8), layout='constrained')
    counts, _, _ = ax.hist(z, bins=edges, color='#999999', edgecolor='black', lw=1.05)
    assert counts.sum() == len(z)
    ax.set_xlim(0, xmax)
    ax.set_ylim(0, counts.max()*1.16)
    ax.xaxis.set_major_locator(MultipleLocator(xstep))
    ax.yaxis.set_major_locator(MultipleLocator(ystep))
    ax.yaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
    ax.xaxis.set_minor_locator(AutoMinorLocator(5))
    ax.yaxis.set_minor_locator(AutoMinorLocator(4))
    ax.tick_params(which='both', direction='in', top=True, right=True, pad=6)
    ax.tick_params(which='major', length=7, width=1.5)
    ax.tick_params(which='minor', length=3.5, width=1)
    ax.set_xlabel(r'Redshift $z$', fontsize=23)
    ax.set_ylabel('Number of galaxies', fontsize=23)
    ax.text(.966, .94, f'{name}\n$N$ = {len(z):,}', transform=ax.transAxes,
            ha='right', va='top', fontsize=18)
    for ext in ('png','pdf'):
        fig.savefig(folder/f'{name.lower()}_redshift_histogram.{ext}',dpi=220)
    print(name, int(counts.sum()), np.median(z))
    plt.close(fig)


if __name__ == '__main__':
    draw('SDSS', 'Z', .20, 50, .05, 2000)
    draw('JADES', 'z_Spec', 7.5, 15, 1, 20)
