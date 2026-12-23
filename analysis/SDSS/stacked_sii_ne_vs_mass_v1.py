#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
スクリプトの概要:
logM* ビンごとに
  [SII]6717,6731 フラックスをスタック
→ MCで ratio 分布
→ PyNebで ne 分布
→ P16, P50, P84 を保存・描画
→ 完全なサンプルのみを対象とする


使用方法:
    stacked_sii_ne_vs_mass_v1.py [オプション]

著者: A. M.
作成日: 2026-02-16

参考文献:
    - PEP 8:                  https://peps.python.org/pep-0008/
    - PEP 257 (Docstring規約): https://peps.python.org/pep-0257/
    - Python公式ドキュメント:    https://docs.python.org/ja/3/
    - Curti+17
"""


# === 必要なモジュールのインポート ===
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from astropy.table import Table
import re
import matplotlib.gridspec as gridspec
from pathlib import Path
from astropy.cosmology import Planck18 as cosmo
import astropy.units as u
from scipy.stats import binned_statistic_2d


# -----------------------
# 軸の設定
# -----------------------
# 軸の設定
plt.rcParams.update({
    # --- 図全体 ---
    "figure.figsize": (12, 6),       # 図サイズ
    "font.size": 20,                 # 全体フォントサイズ
    "axes.labelsize": 24,            # 軸ラベルのサイズ
    "axes.titlesize": 20,            # タイトルのサイズ
    "axes.grid": False,              # グリッドOFF

    # --- 目盛り設定 (ticks) ---
    "xtick.direction": "in",         # x軸目盛りの向き
    "ytick.direction": "in",         # y軸目盛りの向き
    "xtick.top": True,               # 上にも目盛り
    "ytick.right": True,             # 右にも目盛り

    # 主目盛り（major ticks）
    "xtick.major.size": 20,          # 長さ
    "ytick.major.size": 20,
    "xtick.major.width": 2,          # 太さ
    "ytick.major.width": 2,

    # 補助目盛り（minor ticks）
    "xtick.minor.visible": True,     # 補助目盛りON
    "ytick.minor.visible": True,
    "xtick.minor.size": 8,           # 長さ
    "ytick.minor.size": 8,
    "xtick.minor.width": 1.5,        # 太さ
    "ytick.minor.width": 1.5,

    # --- 目盛りラベル ---
    "xtick.labelsize": 20,           # x軸ラベルサイズ
    "ytick.labelsize": 20,           # y軸ラベルサイズ

    # --- フォント ---
    "font.family": "STIXGeneral",
    "mathtext.fontset": "stix",
})


# ==========================================
# Imports
# ==========================================
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from astropy.table import Table
from astropy.cosmology import Planck18 as cosmo
import astropy.units as u

# ==========================================
# 入出力
# ==========================================
current_dir = os.getcwd()
fits_path = os.path.join(current_dir, "results/fits/mpajhu_dr7_v5_2_merged_zlt0.2_Lgt1e+39.fits")
# csv_path = os.path.join(current_dir, "results/Samir16/Samir16in_standard_re_v1.csv")

out_csv = os.path.join(current_dir, "results/csv/stacked_sii_ratio_vs_mass_COMPLETE_v1.csv")
out_png = os.path.join(current_dir, "results/figure/stacked_sii_ratio_vs_mass_COMPLETE_v1.png")

os.makedirs(os.path.dirname(out_csv), exist_ok=True)
os.makedirs(os.path.dirname(out_png), exist_ok=True)

# ==========================================
# パラメータ
# ==========================================
BIN_WIDTH = 0.2
NMIN = 100
N_MC = 5000
# Lcut = 1e39              # 完全サンプル条件

UNIT_FLUX = 1e-17        # MPA-JHU flux単位

# ==========================================
# 読み込み
# ==========================================
tab = Table.read(fits_path, hdu=1)
df = tab.to_pandas()
# df = pd.read_csv(csv_path)

# ==========================================
# 基本量の計算
# ==========================================
z = df["Z"].values

F6716 = df["SII_6717_FLUX"].values * UNIT_FLUX
F6731 = df["SII_6731_FLUX"].values * UNIT_FLUX
err6716 = df["SII_6717_FLUX_ERR"].values * UNIT_FLUX
err6731 = df["SII_6731_FLUX_ERR"].values * UNIT_FLUX

sn6716 = F6716 / err6716
sn6731 = F6731 / err6731

# luminosity
d_L = cosmo.luminosity_distance(z).to(u.cm).value
L6716 = 4 * np.pi * d_L**2 * F6716
L6731 = 4 * np.pi * d_L**2 * F6731

df["R_SII"] = F6716 / F6731

# ==========================================
# マスク定義
# ==========================================
def valid_mass(x):
    x = np.asarray(x, float)
    m = np.isfinite(x)
    m &= (x > 0) & (x < 13)
    return m

m_sii = (
    np.isfinite(F6716) & np.isfinite(F6731) &
    np.isfinite(err6716) & np.isfinite(err6731) &
    (err6716 > 0) & (err6731 > 0)
)

m_sm = valid_mass(df["sm_MEDIAN"])
m_ratio = np.isfinite(df["R_SII"])

mask_all = m_sii & m_sm & m_ratio

# 完全サンプル
# m_complete = mask_all & (L6716 >= Lcut) & (L6731 >= Lcut)
m_complete = mask_all
# m_incomplete = mask_all & (~m_complete)

# ==========================================
# ビン作成
# ==========================================
logM = df.loc[m_complete, "sm_MEDIAN"].values

edges = np.arange(
    np.floor(logM.min()/BIN_WIDTH)*BIN_WIDTH,
    np.ceil(logM.max()/BIN_WIDTH)*BIN_WIDTH + BIN_WIDTH,
    BIN_WIDTH
)

# ==========================================
# スタック用関数
# ==========================================
def weighted_mean(flux, err):
    w = 1.0 / err**2
    mu = np.sum(w * flux) / np.sum(w)
    sigma = np.sqrt(1.0 / np.sum(w))
    return mu, sigma

rng = np.random.default_rng()

rows = []


# ==========================================
# メインstack（完全サンプルのみ）
# ==========================================
for lo, hi in zip(edges[:-1], edges[1:]):

    m_bin = (
        m_complete &
        (df["sm_MEDIAN"] >= lo) &
        (df["sm_MEDIAN"] < hi)
    )

    N = np.sum(m_bin)
    if N < NMIN:
        continue

    f1 = F6716[m_bin]
    e1 = err6716[m_bin]
    f2 = F6731[m_bin]
    e2 = err6731[m_bin]

    F1, e1_stack = weighted_mean(f1, e1)
    F2, e2_stack = weighted_mean(f2, e2)

    # Monte Carlo for ratio
    f1_mc = rng.normal(F1, e1_stack, N_MC)
    f2_mc = rng.normal(F2, e2_stack, N_MC)

    valid = (f2_mc > 0)
    R_mc = f1_mc[valid] / f2_mc[valid]

    R50 = np.nanmedian(R_mc)
    R16 = np.nanpercentile(R_mc, 16)
    R84 = np.nanpercentile(R_mc, 84)

    rows.append(dict(
        logM_lo=lo,
        logM_hi=hi,
        logM_cen = 0.5*(lo+hi),
        N = N,
        R_med = R50,
        R_err_lo = R50 - R16,
        R_err_hi = R84 - R50,
        N_MC_valid=int(valid.sum()),
    ))

res = pd.DataFrame(rows)
res.to_csv(out_csv, index=False)
print("Saved:", out_csv)

# ==========================================
# 描画
# ==========================================
fig, ax = plt.subplots(figsize=(6,6))

# 描画前に必ず定義
df["R_SII"] = F6716 / F6731

# # 不完全（薄グレー）
# ax.scatter(
#     df.loc[m_incomplete, "sm_MEDIAN"],
#     df.loc[m_incomplete, "R_SII"],
#     s=0.01,
#     marker='.',
#     alpha=0.8,
#     color="gray",
# )


# 完全（青）
ax.scatter(
    df.loc[m_complete, "sm_MEDIAN"],
    df.loc[m_complete, "R_SII"],
    s=0.01,
    marker='.',
    alpha=0.8,
    color="C0",
)

# stack結果（完全なものとそうでないものの色を分ける）
thr = 10.0

x = res["logM_cen"].values
y = res["R_med"].values
yerr = np.vstack([res["R_err_lo"].values, res["R_err_hi"].values])

mask_lt = x < thr
mask_ge = ~mask_lt

# x < 10（白四角・黒縁）
ax.errorbar(
    x[mask_lt], y[mask_lt],
    yerr=yerr[:, mask_lt],
    fmt="s", mec="black", mfc="k",
    ecolor="k", color="k",  # 誤差線色/線色（同時指定）
    capsize=3, label=f"x < {thr}"
)

# x >= 10（黒四角）
ax.errorbar(
    x[mask_ge], y[mask_ge],
    yerr=yerr[:, mask_ge],
    fmt="s", mec="black", mfc="black",
    ecolor="k", color="k",
    capsize=3, label=f"x ≥ {thr}"
)


ax.set_xlabel(r"log ($M_\star$/M$_\odot$)")
ax.set_ylabel(r"[SII] 6717 / 6731")
ax.set_xlim(9,11)
ax.set_ylim(0.5,2.0)

for spine in ax.spines.values():
    spine.set_linewidth(2)

plt.tight_layout()
plt.savefig(out_png, dpi=200)
plt.show()

print("Saved:", out_png)


# ==========================================
# countヒートマップを作成
# ==========================================
xbins = np.arange(8, 12.1, 0.01)
ybins = np.arange(0.5, 2.1, 0.01)

count_map, xedge, yedge, _ = (
    binned_statistic_2d(
        df.loc[m_complete, "sm_MEDIAN"],
        df.loc[m_complete, "R_SII"],
        values=None,
        statistic="count",
        bins=[xbins, ybins]
    )
)

fig, ax = plt.subplots(figsize=(8,6))
fig.subplots_adjust(left=0.15, right=0.85, bottom=0.15, top=0.85)

# vmin = np.nanpercentile(count_map,5) # 下限を5パーセンタイルに設定（必要に応じて調整）
# vmax = np.nanpercentile(count_map,95) # 上限を95パーセンタイルに設定（必要に応じて調整）
vmin = 0 # 下限を5パーセンタイルに設定（必要に応じて調整）
vmax = 50 # 上限を95パーセンタイルに設定（必要に応じて調整）

plt.pcolormesh(
    xedge,
    yedge,
    count_map.T,
    vmin=vmin, vmax=vmax,  # カラーマップの範囲を固定（必要に応じて調整）
    shading="auto",
    cmap="viridis" # 必要に応じて調整
)

plt.colorbar()

# x < 10（白四角・黒縁）
ax.errorbar(
    x[mask_lt], y[mask_lt],
    yerr=yerr[:, mask_lt],
    fmt="s", mec="white", mfc="None",
    ecolor="white", color="white",  # 誤差線色/線色（同時指定）
    capsize=3, label=f"x < {thr}"
)

# x >= 10（黒四角）
ax.errorbar(
    x[mask_ge], y[mask_ge],
    yerr=yerr[:, mask_ge],
    fmt="s", mec="white", mfc="None",
    ecolor="white", color="white",
    capsize=3, label=f"x ≥ {thr}"
)

ax.set_xlabel(r"log ($M_\star$/M$_\odot$)")
ax.set_ylabel(r"[SII] 6717 / 6731")
ax.set_xlim(8,12)

for spine in ax.spines.values():
    spine.set_linewidth(2)
plt.tight_layout()
# 保存
fig_dir = os.path.join(current_dir, "results/figure/heatmaps")
os.makedirs(fig_dir, exist_ok=True)
save_path_count = os.path.join(
    fig_dir,
    "heat_sm_sii_ratio_count_sdss.png"
)

plt.savefig(save_path_count)
print(f"Saved heatmap to: {save_path_count}")
plt.show()