from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "figure.figsize": (6, 6), "font.size": 28,
    "axes.labelsize": 24, "axes.titlesize": 28, "axes.linewidth": 2,
    "axes.grid": False, "xtick.direction": "in", "ytick.direction": "in",
    "xtick.top": True, "ytick.right": True,
    "xtick.major.size": 16, "ytick.major.size": 16,
    "xtick.major.width": 2, "ytick.major.width": 2,
    "xtick.minor.visible": True, "ytick.minor.visible": True,
    "xtick.minor.size": 4, "ytick.minor.size": 4,
    "xtick.minor.width": 1.5, "ytick.minor.width": 1.5,
    "xtick.labelsize": 24, "ytick.labelsize": 24,
    "font.family": "STIXGeneral", "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
})

OUTPUT = Path(__file__).resolve().parents[2] / "output" / "pdf"

lam_SII = 0.6731   # [S II] 6731 (um, rest)
lam_OII = 0.3727   # [O II] 3727 (um, rest)
nirspec = (0.6, 5.3)
sdss = (0.38, 0.92)
blue = "#2f7ed8"

z = np.linspace(0, 10, 400)
fig, ax = plt.subplots(figsize=(8, 7), layout="constrained")

ax.axhspan(*nirspec, color="#f4c7a6", alpha=0.35, lw=0)
ax.axhspan(*sdss, color="gray", alpha=0.3, lw=0)
ax.text(0.3, 4.78, "Near-infrared\nJWST/NIRSpec: 0.6–5.3 μm", color="#a0522d", fontsize=21, va="center")
ax.text(9.75, 0.65, "Optical (SDSS: 0.38–0.92 μm)", color="dimgray", fontsize=21, ha="right", va="center")

ax.plot(z, lam_SII * (1 + z), color=blue, lw=2.5)
ax.plot(z, lam_OII * (1 + z), color=blue, lw=1.8, ls="--")
ax.text(1.2, 2.45, "[S II]", color=blue, fontsize=21)
ax.text(5.6, 1.75, "[O II]", color=blue, fontsize=21)


ax.set_xlim(0, 10)
ax.set_xticks(np.arange(0, 11, 2))
ax.set_ylim(0, 5.3)
ax.set_xlabel("Redshift $z$")
ax.set_ylabel("Observed wavelength [μm]")
ax.grid(alpha=0.3)
OUTPUT.mkdir(parents=True, exist_ok=True)
fig.savefig(OUTPUT / "obs_wavelength_vs_z_en.pdf")
fig.savefig(OUTPUT / "obs_wavelength_vs_z_en.png", dpi=200)
print(f"Saved {OUTPUT / 'obs_wavelength_vs_z_en.pdf'} and {OUTPUT / 'obs_wavelength_vs_z_en.png'}")