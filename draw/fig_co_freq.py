import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 14, "font.family": "DejaVu Sans"})

# CO rest frequencies (GHz)
co = {"1–0": 115.271, "2–1": 230.538, "3–2": 345.796,
      "4–3": 461.041, "5–4": 576.268, "6–5": 691.473}
# ALMA bands in operation (GHz)
bands = {1: (35, 50), 3: (84, 116), 4: (125, 163), 5: (163, 211),
         6: (211, 275), 7: (275, 373), 8: (385, 500), 9: (602, 720), 10: (787, 950)}

z = np.linspace(0, 6, 400)
fig, ax = plt.subplots(figsize=(9.2, 5.6))

for b, (lo, hi) in bands.items():
    ax.axhspan(lo, hi, color="gray", alpha=0.18, lw=0)
    for e in (lo, hi): ax.axhline(e, color="white", lw=1.5)
    ax.text(5.95, np.sqrt(lo * hi), f"Band {b}", ha="right", va="center",
            fontsize=10, color="dimgray")

ax.axvspan(2, 4, color="#2f7ed8", alpha=0.12, lw=0)
ax.text(3, 1150, "$z=2$–4", ha="center", va="center", color="#2f7ed8")

colors = plt.cm.viridis(np.linspace(0, 0.85, len(co)))
for (lab, nu), c in zip(co.items(), colors):
    ax.plot(z, nu / (1 + z), color=c, lw=2, label=f"CO({lab})")

ax.set_yscale("log")
ax.set_xlim(0, 6); ax.set_ylim(30, 1400)
ax.set_yticks([30, 50, 100, 200, 500, 1000])
ax.set_yticklabels(["30", "50", "100", "200", "500", "1000"])
ax.set_xlabel("Redshift $z$")
ax.set_ylabel("Observed frequency [GHz]")
ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=12, frameon=False)
fig.tight_layout()
fig.savefig("co_freq_vs_z_en.pdf")
fig.savefig("co_freq_vs_z_en.png", dpi=200)
