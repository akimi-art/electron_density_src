"""Plot archived DR3 fixed-mass measurements with their original MC intervals and MCMC."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.container import ErrorbarContainer
root=Path(__file__).resolve().parents[2]/'results'
src=root/'csv/stacked_sii_ne_vs_z_fixed_mass'
FIG=root/'figure/ne_z_dr3_legacy'
data=pd.read_csv(src/'density_results.csv')
replay=pd.read_csv(root/'sii_stacks_v3/legacy_fixed_mass/summary.csv')
np.testing.assert_allclose(data.iloc[1:]['ne'],replay.query("release=='DR3'")['ne'])
summaries=json.loads((src/'mcmc_fit.json').read_text())
curve=pd.read_csv(src/'mcmc_curve.csv')
grid,low,high=curve.z,curve.log_ne_p16,curve.log_ne_p84
y=data.log_ne
plt.rcParams.update({'font.family':'STIXGeneral','mathtext.fontset':'stix','font.size':26,
    'axes.linewidth':2,'xtick.major.size':14,'ytick.major.size':14,'xtick.major.width':2,
    'ytick.major.width':2,'xtick.minor.visible':True,'ytick.minor.visible':True,
    'xtick.minor.width':1.4,'ytick.minor.width':1.4})
orange='#D98200'
crimson='crimson'
def symbol_legend(ax, fontsize):
    """Show only the data marker for measurements; preserve model line styles."""
    handles, labels = ax.get_legend_handles_labels()
    handles = [handle.lines[0] if isinstance(handle, ErrorbarContainer) else handle
               for handle in handles]
    ax.legend(handles, labels, fontsize=fontsize, loc='upper left', frameon=False,
              numpoints=1)

fig, ax = plt.subplots(figsize=(6, 6))
ax.fill_between(grid, low, high, color='0.8', alpha=0.7, linewidth=0)
# A single curve evaluated at the posterior median parameters.
ax.plot(grid, summaries['log10_c']['median']+summaries['p']['median']*np.log10(1+grid),
        color='black', lw=1.6,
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
                fmt=marker, color=color, capsize=10, capthick=2, elinewidth=1.8, ms=12 if marker == 'o' else 19, label=label, zorder=3)
ax.set_xlabel(r'$z$')
ax.set_ylabel(r'$\log(n_{\rm e}/{\rm cm}^{-3})$')
ax.set_xlim(-.18, grid.max())
ax.set_ylim(min(1.45,y.min()-.18),max(3.22,high.max()+.12))
for spine in ax.spines.values():
    spine.set_linewidth(2)
ax.tick_params(direction='in', top=True, right=True)
symbol_legend(ax, fontsize=13)
fig.tight_layout()
FIG.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(FIG.with_suffix('.png'), dpi=200)
fig.savefig(FIG.with_suffix('.pdf'))
