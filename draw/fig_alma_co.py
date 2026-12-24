import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from astropy.cosmology import Planck18 as cosmo

plt.rcParams.update({"font.size": 14, "font.family": "serif", "mathtext.fontset": "dejavuserif"})

# --- CMB effect (same as the CMB-contrast figure; da Cunha et al. 2013) ---
h = 6.62607015e-27; k = 1.380649e-16
T0_CMB = 2.73; beta = 2.0; T0_kin = 18.0
def B_nu(nu, T): return 1.0 / np.expm1(h * nu / (k * T))   # constant prefactor cancels
def T_heated(T0, z):
    p = 4 + beta
    return (T0**p + T0_CMB**p * ((1 + z)**p - 1))**(1 / p)
def frac(nu, z): return 1 - B_nu(nu, T0_CMB * (1 + z)) / B_nu(nu, T_heated(T0_kin, z))

nu43 = 461.041e9          # CO(4-3) rest frequency [Hz]
z_snake = 1.036
t_snake = 52.0 / 60.0     # on-source time of the Cosmic Snake [hr]

def flux_ratio(z):
    dl = cosmo.luminosity_distance(z).value
    dl0 = cosmo.luminosity_distance(z_snake).value
    return ((1 + z) / dl**2) / ((1 + z_snake) / dl0**2) * frac(nu43, z) / frac(nu43, z_snake)

for zz in (2, 3, 4):
    r = flux_ratio(zz); print(zz, round(r, 3), round(t_snake / r**2, 1), "hr")

bands = {3: (84, 116), 4: (125, 163), 5: (163, 211), 6: (211, 275), 7: (275, 373)}
blue = "#2f7ed8"
z = np.linspace(0.5, 5, 400)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

# (a) observed frequency of CO(4-3)
for b, (lo, hi) in bands.items():
    ax1.axhspan(lo, hi, color="gray", alpha=0.2, lw=0)
    for e in (lo, hi): ax1.axhline(e, color="white", lw=1.5)
    ax1.text(4.93, 0.5 * (lo + min(hi, 330)), f"Band {b}", ha="right", va="center", fontsize=11, color="dimgray")
ax1.axvspan(2, 4, color=blue, alpha=0.12, lw=0)
ax1.plot(z, nu43 / 1e9 / (1 + z), color="k", lw=2)
ax1.plot(z_snake, nu43 / 1e9 / (1 + z_snake), "*", color="#d62728", ms=16, mec="k", zorder=5)
ax1.text(z_snake + 0.12, nu43 / 1e9 / (1 + z_snake) + 12, "Cosmic Snake", fontsize=12, color="#d62728")
ax1.text(3, 305, "$z=2$–4", ha="center", color=blue)
ax1.text(1.25, 140, "CO(4–3)", fontsize=13)
ax1.set_xlim(0.5, 5); ax1.set_ylim(60, 330)
ax1.set_xlabel("Redshift $z$"); ax1.set_ylabel("Observed frequency [GHz]")
ax1.text(0.03, 0.96, "(a)", transform=ax1.transAxes, va="top")

# (b) flux relative to the Cosmic Snake and required time
r = flux_ratio(z)
ax2.axvspan(2, 4, color=blue, alpha=0.12, lw=0)
ax2.plot(z, r, color="k", lw=2)
ax2.plot(z_snake, 1, "*", color="#d62728", ms=16, mec="k", zorder=5)
zp = np.array([2, 3, 4]); rp = flux_ratio(zp)
ax2.plot(zp, rp, "o", color="k", ms=6)
for a, b in zip(zp, rp): ax2.text(a + 0.08, b * 1.15, f"{b:.2f}", fontsize=12)
ax2.set_yscale("log")
ax2.set_xlim(0.5, 5); ax2.set_ylim(0.02, 5)
ax2.set_xlabel("Redshift $z$"); ax2.set_ylabel("Flux relative to the Cosmic Snake")
ax2.text(0.03, 0.96, "(b)", transform=ax2.transAxes, va="top")
ax2.text(3, 3.2, "$z=2$–4", ha="center", color=blue)
sec = ax2.secondary_yaxis("right", functions=(lambda x: t_snake / np.clip(x, 1e-6, None)**2,
                                              lambda t: np.sqrt(t_snake / np.clip(t, 1e-6, None))))
sec.set_ylabel("Required on-source time [hr]")
sec.set_yticks([0.1, 1, 10, 100, 1000]); sec.set_yticklabels(["0.1", "1", "10", "100", "1000"])

fig.tight_layout()
fig.savefig("alma_co_feasibility.pdf"); fig.savefig("alma_co_feasibility.png", dpi=200)
