"""SDSS DR7 × DR17 の u バンド画像と円形化有効半径。

--nearby で 0.10 ≤ z < 0.15 を別フォルダに出力。--rank で選択済みFITSから
順位を再計算する。測光表と画像はローカルにない場合だけ取得する。
"""
import argparse
from io import BytesIO
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import numpy as np
import pandas as pd
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.nddata import Cutout2D
from astropy.wcs import WCS
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/data_SDSS"
FRAMES = DATA / "SDSS_query"
OUT = ROOT / "results/figure/dr17_examples"
SAMPLE = ROOT / "results/fits/sdss_sample_v2_zlt0.1879_Lgt1e+39_Ka03_Reu.fits"
RANKED = OUT / "sdss_u_ranked.csv"


def photometry(ids):
    """Reuse previous SkyServer query batches if they cover the same sample."""
    cache = [FRAMES / "dr17_examples" / f"{prefix}{i}.csv" for prefix in ("photo", "u") for i in range(6)]
    if all(p.exists() for p in cache):
        gr, uv = [pd.concat(pd.read_csv(p, comment="#", dtype={"objID": str})
                           for p in group) for group in (cache[:6], cache[6:])]
        table = gr.merge(uv, on="objID", validate="1:1")
        if set(table.objID) == set(ids):
            return table

    tables = []
    for start in range(0, len(ids), 85):
        batch = ids.iloc[start:start+85]
        raw = FRAMES / "dr17_examples" / OUT.name
        raw.mkdir(parents=True, exist_ok=True)
        path = raw / f"photometry_{start:04d}.csv"
        if path.exists():
            part = pd.read_csv(path, dtype={"objID": str})
            if set(part.objID) == set(batch):
                tables.append(part)
                continue
        sql = ("SELECT objID,clean,petroMag_u,petroMagErr_u,petroR50_u,petroR90_u "
               "FROM PhotoObj WHERE objID IN (" + ",".join(batch) + ")")
        url = "https://skyserver.sdss.org/dr17/SkyServerWS/SearchTools/SqlSearch?"
        with urlopen(url + urlencode(dict(cmd=sql, format="csv")), timeout=90) as res:
            part = pd.read_csv(BytesIO(res.read()), comment="#", dtype={"objID": str})
        if set(part.objID) != set(batch):
            raise ValueError("Incomplete DR17 photometry")
        part.to_csv(path, index=False)
        tables.append(part)
    return pd.concat(tables)


def rank(nearby=False):
    lo, hi = (.10, .15) if nearby else (.15, .2)
    with fits.open(SAMPLE) as hdus:
        d = hdus[1].data
        d = d[(d["Z"] >= lo) & (d["Z"] < hi)]
        with np.errstate(divide="ignore", invalid="ignore"):
            q = (d["Re_circ_arcsec"] / d["Re_maj_arcsec"])**2
            ratio = d["Re_circ_arcsec_u"] / d["Re_circ_arcsec"]
            concentration = d["petroR90_r"] / d["petroR50_r"]
        keep = (d["RE_SANE_u"] & d["RE_SANE"] & d["SPEC_MATCHED"] & d["IS_PRIMARY"]
                & (d["petroR50_r"] >= 3) & (d["petroR90_r"] >= 7) & (d["petroR90_r"] <= 13)
                & (q >= .6) & (ratio > .6) & (ratio < 1.8)
                & (d["Re_circ_arcsec_u"] >= 2) & (concentration < 2.7))
        if nearby:
            # Apply the same final cuts before querying SkyServer to reduce traffic.
            keep &= (q >= .75) & (d["petroR50_u"] >= 2) & (d["petroR90_u"] > d["petroR50_u"])
        cols = ["Z", "Re_circ_arcsec_u", "petroR50_r", "PLATEID", "MJD", "FIBERID"]
        t = pd.DataFrame({k: d[k][keep].tolist() for k in cols})
        t["objID"] = d["BESTOBJID"][keep].astype(str)
        t["q_r"] = q[keep]
    dr = pd.read_csv(DATA / "DR17/sdss_legacy_spec_radius.csv", dtype={"bestObjID": str},
                     usecols=["bestObjID", "phot_ra", "phot_dec"])
    t = t.merge(dr.drop_duplicates("bestObjID"), left_on="objID", right_on="bestObjID")
    t = t.dropna().sort_values("petroR50_r", ascending=False).drop_duplicates("objID")
    t = t.merge(photometry(t.objID), on="objID", validate="1:1")
    r = t.petroR50_u
    ok = ((t.clean == 1) & (t.q_r >= .75) & (r >= 2) & (t.petroR90_u > r)
          & t.petroMag_u.between(0, 30) & (t.petroMagErr_u > 0) & (t.petroMagErr_u <= .15))
    # Petrosian R50 is used only for ranking, not for the overlay.
    s = t[ok].copy()
    s["mu_u"] = s.petroMag_u + 2.5*np.log10(2*np.pi*s.petroR50_u**2)
    print(f"Candidates: {len(t)} -> {len(s)}")
    return s.sort_values("mu_u")


def cutout(row):
    obj = int(row.objID)
    run, cam, field = (obj >> 32) & 65535, (obj >> 29) & 7, (obj >> 16) & 4095
    path = FRAMES / f"frame-u-{run:06d}-{cam}-{field:04d}.fits.bz2"
    if not path.exists():
        url = f"https://data.sdss.org/sas/dr17/eboss/photoObj/frames/301/{run}/{cam}/{path.name}"
        tmp = path.with_suffix(".part")
        with urlopen(url, timeout=120) as res:
            tmp.write_bytes(res.read())
        fits.getdata(tmp)
        tmp.replace(path)
    data, header = fits.getdata(path, header=True)
    center = SkyCoord(row.phot_ra, row.phot_dec, unit="deg")
    image = Cutout2D(data, center, 100, wcs=WCS(header), mode="strict")
    h = image.wcs.to_header()
    h["BUNIT"] = header.get("BUNIT", "nanomaggy")
    h["FILTER"], h["OBJID"], h["RE_ARC"] = "u", str(obj), row.Re_circ_arcsec_u
    fits.writeto(OUT / f"u_{obj}.fits", image.data, h, overwrite=True)
    return image, center


def fiber_centers(rows):
    """Match each aperture by its actual spectrum, not just the galaxy ID."""
    keys = ["plate", "mjd", "fiberID", "bestObjID"]
    spec = pd.read_csv(DATA / "DR17/sdss_legacy_spec_radius.csv",
                       usecols=keys + ["spec_ra", "spec_dec"], dtype={"bestObjID": str})
    lookup = spec.set_index(keys)
    index = pd.MultiIndex.from_frame(rows[["PLATEID", "MJD", "FIBERID", "objID"]], names=keys)
    coords = lookup.loc[index]
    if len(coords) != len(rows) or coords.isna().any().any():
        raise ValueError("Missing or ambiguous fiber coordinates")
    return SkyCoord(coords.spec_ra, coords.spec_dec, unit="deg")


def draw(ax, row, index, fiber=None, enhanced=False):
    image, center = cutout(row)
    b = image.data
    vmin = -1
    if not enhanced and fiber is None:
        display = np.arcsinh((gaussian_filter(b, 1) - np.median(b)) / .022)
        vmax = 3.7
    else:
        # Display only: suppress sky noise and stretch faint emission.
        smooth = gaussian_filter(b, 1.5)
        yy, xx = np.indices(b.shape)
        background = np.median(smooth[np.hypot(xx-49.5, yy-49.5) > 35])
        display = np.arcsinh((smooth - background) / .010)
        vmax = 4.75
        if enhanced and fiber is None:
            # Lower the sky pedestal, keeping the same stretch for all galaxies.
            display = np.arcsinh((smooth - background) / .018)
            vmin, vmax = -.22, 4.05
    ax.imshow(display, origin="lower", cmap="gray", vmin=vmin, vmax=vmax)
    radius = row.Re_circ_arcsec_u
    rings = [(center, radius, "#51efff", fr"$R_{{\rm e,\it u}}={radius:.2f}^{{\prime\prime}}$")]
    if fiber is not None:
        rings.append((fiber, 1.5, "#ff9638", "Fiber (3″ diameter)"))
    for origin, size, color, name in rings:
        ring = origin.directional_offset_by(np.linspace(0, 360, 361)*u.deg, size*u.arcsec)
        x, y = image.wcs.world_to_pixel(ring)
        check = origin.separation(image.wcs.pixel_to_world(x, y)).arcsec
        np.testing.assert_allclose(check, size, atol=1e-5)
        line, = ax.plot(x, y, color=color, lw=1.6, label=name)
        line.set_path_effects([pe.Stroke(linewidth=2.8, foreground="#00151c"), pe.Normal()])
    # Use the local angular scale at the bar, independent of image orientation.
    x0, y0 = 11, 6
    sky = image.wcs.pixel_to_world
    scale = sky(x0, y0).separation(sky(x0 + 1, y0)).arcsec
    bar_arcsec = 5
    half = bar_arcsec / (2 * scale)
    length = sky(x0 - half, y0).separation(sky(x0 + half, y0)).arcsec
    np.testing.assert_allclose(length, bar_arcsec, atol=1e-4)
    bar, = ax.plot([x0 - half, x0 + half], [y0, y0], color="white",
                   lw=4.5, solid_capstyle="butt")
    label = ax.text(x0, y0 + 2.1, f"{bar_arcsec}″", color="white", fontsize=19,
                    ha="center", va="bottom")
    for artist, width in [(bar, 6.5), (label, 2.8)]:
        artist.set_path_effects([pe.Stroke(linewidth=width, foreground="black"), pe.Normal()])
    print(f"{bar_arcsec} arcsec = {2 * half:.3f} pixels")
    ax.set_title(f"#{index}     $z={row.Z:.4f}$\nSDSS objID {row.objID}", fontsize=17, pad=9, linespacing=1.4)
    if fiber is None:
        ax.set_xlabel(rings[0][3], fontsize=21)
    else:
        ax.legend(loc="upper center", bbox_to_anchor=(.5, 0), ncol=2, fontsize=15,
                  handlelength=1.1, handletextpad=.45, columnspacing=1, frameon=False)
    ax.set(xticks=[], yticks=[])
    print(row.objID, f"Re = {radius:.3f} arcsec")


if __name__ == "__main__":
    plt.rcParams.update({
        "font.family": "STIXGeneral",
        "mathtext.fontset": "stix",
    })
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rank", action="store_true", help="Rebuild the u-band ranking")
    parser.add_argument("--nearby", action="store_true", help="Use 0.10 <= z < 0.15")
    parser.add_argument("--enhanced", action="store_true", help="Stretch faint emission without a fiber overlay")
    parser.add_argument("--fiber", action="store_true", help="Enhanced asinh view with 3 arcsec fiber")
    args = parser.parse_args()
    if args.nearby:
        OUT = OUT / "nearby"
        RANKED = OUT / RANKED.name
    OUT.mkdir(parents=True, exist_ok=True)
    FRAMES.mkdir(parents=True, exist_ok=True)
    source = RANKED if RANKED.exists() else OUT / "bright_u.csv"
    if args.rank or not source.exists():
        rows = rank(args.nearby)
        rows.to_csv(RANKED, index=False)
    else:
        rows = pd.read_csv(source, dtype={"objID": str})
    rows = rows.head(3)
    centers = fiber_centers(rows) if args.fiber else [None] * len(rows)
    prefix = "bright_u_re_fiber" if args.fiber else ("bright_u_re_enhanced" if args.enhanced else "bright_u_re")
    for i, row in enumerate(rows.itertuples(), 1):
        fig, ax = plt.subplots(figsize=(4, 5.4), layout="constrained")
        draw(ax, row, i, centers[i-1], enhanced=args.enhanced)
        for ext in ("png", "pdf"):
            fig.savefig(OUT / f"{prefix}_rank{i}.{ext}", dpi=180,
                        bbox_inches="tight", pad_inches=.06)
        plt.close(fig)
