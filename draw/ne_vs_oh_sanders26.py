"""Plot Sanders+26 Table 2 and fit detections with finite log errors."""
from pathlib import Path
import re

import emcee
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RESULTS = Path(__file__).resolve().parents[2] / "results"
TABLE = RESULTS / "Sanders26/Sanders26_table2.txt"
OUTPUT = RESULTS / "figure/Sanders26/ne_vs_oh_sanders26.png"
BLUE = "#28578b"


def measurement(field):
    # Table 2 wraps the final digit and each uncertainty in TeX braces.
    plain = field.translate(str.maketrans("", "", "${}"))
    match = re.fullmatch(r"([\d.]+)_-([\d.]+)\^\+([\d.]+)", plain)
    if not match:
        raise ValueError(field)
    return tuple(map(float, match.groups()))


def read_table():
    detections, limits = [], []
    missing = 0
    for row in TABLE.read_text(encoding="utf-8").splitlines():
        if not row.startswith(("GOODSN-", "COSMOS-")):
            continue
        fields = row.split("\t")
        density = fields[6].strip()
        if density == "cdots":
            missing += 1
            continue
        oh = measurement(fields[9].strip())
        if density.startswith("<"):
            limits.append((*oh, float(density[1:])))
        else:
            detections.append((*oh, *measurement(density)))
    print(f"Measured {len(detections)}, limits {len(limits)}, missing {missing}")
    return np.array(detections), limits


def fit_relation(data, grid):
    # Approximate asymmetric errors by their mean on each plotted axis.
    x, left, right, n, low, high = data.T
    y = np.log10(n)
    sx = (left + right) / 2
    sy = (np.log10(n + high) - np.log10(n - low)) / 2

    def log_prob(params):
        slope, intercept, scatter = params
        if not (-10 < slope < 10 and -5 < intercept < 10 and 0 < scatter < 5):
            return -np.inf
        variance = sy**2 + (slope * sx)**2 + scatter**2
        residual = y - intercept - slope * (x - 8.3)
        return -0.5 * np.sum(np.log(variance) + residual**2 / variance)

    rng = np.random.RandomState(26)
    start = [0.4, 2.5, 0.2] + rng.normal(0, 0.03, (32, 3))
    sampler = emcee.EnsembleSampler(len(start), 3, log_prob)
    sampler.random_state = rng.get_state()
    sampler.run_mcmc(start, 3000)
    samples = sampler.get_chain(discard=750, thin=10, flat=True)
    print("Fit N =", len(x), "median slope, intercept, scatter =", np.median(samples, axis=0))
    lines = samples[:, 1, None] + samples[:, 0, None] * (grid - 8.3)
    return np.percentile(lines, [16, 50, 84], axis=0)


def main():
    data, _ = read_table()
    # Use the same sample for plotting and fitting. Both log error bounds must be finite.
    data = data[data[:, 3] > data[:, 4]]
    plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix",
                         "font.size": 28, "axes.linewidth": 2})
    fig, ax = plt.subplots(figsize=(6, 6), dpi=200)
    fig.subplots_adjust(left=.21, right=.97, bottom=.19, top=.96)
    grid = np.linspace(7.5, 8.9, 250)
    lower, median, upper = fit_relation(data, grid)
    ax.fill_between(grid, lower, upper, color=".86", edgecolor=".77")
    ax.plot(grid, median, color=".2", lw=1.6, zorder=1)
    x, left, right, n, low, high = data.T
    y = np.log10(n)
    down = y - np.log10(n - low)
    points = ax.errorbar(x, y, xerr=[left, right], yerr=[down, np.log10(n + high) - y],
                         fmt="s", ms=6, color=BLUE)
    ax.set(xlim=(7.5, 8.9), ylim=(1.2, 3.8), xticks=[7.5, 8, 8.5], yticks=[2, 3],
           xlabel=r'$12+\log(\mathrm{O/H})$', ylabel=r'$\log(n_{\mathrm{e}}/\mathrm{cm}^{-3})$')
    ax.minorticks_on()
    ax.tick_params(which="both", top=True, right=True, direction="in", width=2, length=16)
    ax.tick_params(which="minor", length=8, width=1.5)
    ax.legend([points.lines[0]], ["Sanders+26"], fontsize=23, frameon=False,
              loc="upper right", handlelength=1, handletextpad=.4, bbox_to_anchor=(1, .976))
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"Saved {OUTPUT.relative_to(RESULTS)}")


if __name__ == "__main__":
    main()
