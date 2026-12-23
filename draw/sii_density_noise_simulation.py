"""Simulate S/N=5 measurements of the [S II] density diagnostic."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pyneb as pn


LOG_MEAN, LOG_STD = 2.0, 0.3
INPUT_SEED = 43


def flux_trials(true_density, ideal, log_grid, ratio_grid, invert, output):
    """Independent flux errors, with fixed per-line S/N before noise."""
    sn = 5
    trials = 1000
    rng = np.random.default_rng(42)
    flux = np.stack([ideal, np.ones_like(ideal)])
    errors = flux / sn
    draws = rng.normal(flux, errors, size=(trials, *flux.shape))
    a, b = draws[:, 0], draws[:, 1]
    with np.errstate(divide="ignore", invalid="ignore"):
        obs = a / b
        sigma = np.abs(obs) * np.hypot(errors[0] / a, errors[1] / b)
    use = ((a > 0) & (b > 0) & (obs + sigma < ratio_grid[0])
           & (obs - sigma > ratio_grid[-1]))
    density = invert(obs)
    counts = use.sum(axis=1)
    means = np.divide(np.where(use, density, 0).sum(axis=1), counts,
                      out=np.full(trials, np.nan), where=counts > 0)
    truth = true_density.mean()
    delta = means - truth
    factor = means / truth
    np.savetxt(output / "sii_density_trials.csv",
               np.column_stack([np.arange(1, trials+1), counts, means, delta, factor]),
               delimiter=",", header="trial,n_selected,mean_cm-3,delta_cm-3,factor",
               comments="", fmt=["%d", "%d", "%.8f", "%.8f", "%.8f"])
    np.savetxt(output / "sii_density_example.csv",
               np.column_stack([true_density, ideal, a[0], b[0], obs[0], sigma[0],
                                use[0], np.where(use[0], density[0], np.nan)]),
               delimiter=",", comments="", header="n_true,R_true,F6716,F6731,R_obs,sigma_R,selected,n_selected")
    for name, values in [("N", counts), ("delta", delta), ("factor", factor)]:
        print(name, np.nanpercentile(values, [16, 50, 84]))
    print("Empty trials", sum(counts == 0), "Example", counts[0], truth, means[0])
    lo, med, hi = np.nanpercentile(delta, [16, 50, 84])
    flo, fmed, fhi = np.nanpercentile(factor, [16, 50, 84])
    groups = {"Measured": use[0], "Not measured": ~use[0]}
    print({key: mask.sum().item() for key, mask in groups.items()})
    caption = (
        f"log₁₀(nₑ/cm⁻³) を平均{LOG_MEAN}、標準偏差{LOG_STD} dexの正規分布から生成し、"
        f"{len(ideal)}天体の入力を全試行で固定した（入力シード{INPUT_SEED}）。Tₑ = 10,000 K。"
        f"各輝線の真の強度を基準に S/N = {sn} とし、独立なガウスノイズを加えた。"
        f"図は{trials}回のうち第1回の例（輝線ノイズのシード42）。\n"
        "(a) 横軸は真の電子密度、縦軸は模擬観測の [S II] λ6716/λ6731。"
        f"縦軸の表示範囲（0.5〜2.5）外の{np.count_nonzero((obs[0] < .5) | (obs[0] > 2.5))}点も採否判定と集計に含めた。"
        "灰色帯は真の強度から一次誤差伝播で求めた理論比 ±1σ。"
        "各天体の模擬観測強度から誤差を伝播し、比の ±1σ が両側とも変換範囲内の点を Measured とした。"
        "電子密度を両側の誤差付きで求められない点は Not measured とした。\n"
        f"(b) 入力全体と測定できた{counts[0]}天体の模擬観測比から逆算した密度の分布。"
        f"破線は線形密度の算術平均（全体 {truth:.1f}、測定群 {means[0]:.1f} cm⁻³）。\n"
        f"{trials}回の平均値の差（測定群の推定平均 − 入力全体の平均）は中央値 {med:+.1f} cm⁻³"
        f"（16–84パーセンタイル {lo:+.1f}〜{hi:+.1f} cm⁻³）。"
        f"倍率の中央値は {fmed:.2f} 倍（同 {flo:.2f}〜{fhi:.2f} 倍）。"
    )
    (output / "sii_density_noise_two_panel_caption.txt").write_text(caption, encoding="utf-8")
    plot_panels(true_density, obs[0], groups, density[0], log_grid, ratio_grid, sn, output)


def plot_panels(true_density, observed, groups, measured, log_grid, ratio_grid, sn, output):
    red = "#c82126"
    fig, (ax, hist) = plt.subplots(2, 1, sharex=True, figsize=(8.5, 9),
                                  height_ratios=[1.25, 1], layout="constrained")
    x = np.log10(true_density)
    selected = measured[groups["Measured"]]
    relative = np.sqrt(2) / sn
    ax.fill_between(log_grid, ratio_grid*(1-relative), ratio_grid*(1+relative),
                    color="0.9", label=r"True ratio $\pm1\sigma$")
    ax.plot(log_grid, ratio_grid, color="black", lw=1.8)
    for name, marker in [("Measured", "D"), ("Not measured", "o")]:
        mask = groups[name]
        color = red if name == "Measured" else "0.4"
        ax.plot(x[mask], observed[mask], marker, ms=3.5, mew=.7, alpha=.8, color=color,
                zorder=5 if name == "Measured" else 4,
                mfc=color if name == "Measured" else "white", label=f"{name} ({mask.sum()})")
    ax.set(ylabel=r"$[\mathrm{S\,II}]\,\lambda6716/\lambda6731$",
           xlim=(.9, 3.62), ylim=(.5, 2.5))
    ax.text(.97, .95, r"$T_{\rm e}=10{,}000\,\mathrm{K}$" + "\nS/N = 5 per line",
            transform=ax.transAxes, ha="right", va="top", fontsize=16)
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.01),
              frameon=False, fontsize=15, markerscale=1.6, ncol=3, borderaxespad=0,
              handlelength=1, columnspacing=.9, handletextpad=.35)

    # Use shared 0.2 dex bins without clipping either tail.
    log_selected = np.log10(selected)
    both = np.concatenate([x, log_selected])
    first = min(5, int(np.floor(both.min() * 5)))
    last = max(18, int(np.ceil(both.max() * 5)))
    bins = np.arange(first, last + 1) / 5
    ax.set_xlim(bins[0] - .1, bins[-1] + .02)
    hist.hist(x, bins=bins, color="0.84", edgecolor="white", label=f"Input ({len(x)})")
    hist.hist(log_selected, bins=bins, histtype="step", color=red,
              lw=2.5, label=f"Measured ({len(selected)})")
    hist.margins(y=.4)
    for values, color, name in [(true_density, "black", "True mean"),
                                (selected, red, "Mean (measured)")]:
        pos = np.log10(values.mean())
        hist.axvline(pos, ymax=.87, color=color, lw=2, ls="--")
        hist.text(pos, .90, name, transform=hist.get_xaxis_transform(),
                  ha="center", color=color, fontsize=16)
    hist.legend(loc="upper left", frameon=False, fontsize=16, ncol=1,
                handlelength=1.1, columnspacing=1, handletextpad=.45)
    hist.set(xlabel=r"$\log(n_{\rm e}/\mathrm{cm}^{-3})$", ylabel="Number")
    for panel in (ax, hist):
        for spine in panel.spines.values():
            spine.set_linewidth(1.6)
    for ext in ("png", "pdf"):
        fig.savefig(output / f"sii_density_noise_two_panel.{ext}", dpi=250)
    plt.close(fig)
    print("Saved", output / "sii_density_noise_two_panel.png",
          output / "sii_density_noise_two_panel.pdf")


def main():
    pn.atomicData.setDataFile("s_ii_atom_RGJ19.dat")
    pn.atomicData.setDataFile("s_ii_coll_TZ10.dat")
    sulfur = pn.Atom("S", 2)
    rng_input = np.random.default_rng(INPUT_SEED)
    true_density = 10**rng_input.normal(LOG_MEAN, LOG_STD, size=500)
    numerator = tuple(level - 1 for level in sulfur.getTransition(6716))
    denominator = tuple(level - 1 for level in sulfur.getTransition(6731))

    def ratio(density):
        emissivities = sulfur.getEmissivity(10_000, density)
        return emissivities[numerator] / emissivities[denominator]

    ideal = ratio(true_density)
    log_grid = np.linspace(-2, 6, 1601)
    ratio_grid = ratio(10**log_grid)
    # Use the decreasing branch that contains the simulated densities.
    branch_end = np.argmin(ratio_grid) + 1
    log_grid, ratio_grid = log_grid[:branch_end], ratio_grid[:branch_end]
    if not np.all(np.diff(ratio_grid) < 0):
        raise ValueError("Expected a strictly decreasing diagnostic curve.")

    def invert(values):
        return 10**np.interp(values, ratio_grid[::-1], log_grid[::-1],
                             left=np.nan, right=np.nan)

    plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix",
                         "font.size": 20, "axes.labelsize": 24, "pdf.fonttype": 42,
                         "xtick.direction": "in", "ytick.direction": "in",
                         "xtick.top": True, "ytick.right": True,
                         "xtick.major.size": 8, "ytick.major.size": 8,
                         "xtick.major.width": 2, "ytick.major.width": 2,
                         "xtick.minor.visible": True, "ytick.minor.visible": True,
                         "xtick.minor.size": 4, "ytick.minor.size": 4,
                         "xtick.minor.width": 1.5, "ytick.minor.width": 1.5,
                         "xtick.labelsize": 20, "ytick.labelsize": 20})

    output = Path(__file__).resolve().parents[2] / "output" / "pdf"
    output.mkdir(parents=True, exist_ok=True)
    flux_trials(true_density, ideal, log_grid, ratio_grid, invert, output)


if __name__ == "__main__":
    main()
