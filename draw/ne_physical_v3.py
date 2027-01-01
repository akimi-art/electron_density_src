"""Mean-stack SII ratios, Te=10000 K. Run after stack_sii_v3."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator,AutoMinorLocator
import pyneb as pn
from physical_samples_v3 import root,panels
from scipy.optimize import least_squares

out=root/'sii_stacks_v3'
figdir=root/'figure'
sd=pd.read_csv(out/'dr7_catalog.csv')
sd['sample']='local'
dr=pd.read_csv(out/'dr4_spectra.csv')
high=pd.read_csv(root/'table/physical_bins_v3.csv').query("sample=='high_z'").copy()
from sii_fit_v3 import fit,ratio,logn
for i,r in high.iterrows():
    d=dr[(dr.quantity==r.quantity)&(dr.bin==r.bin)]
    x=d.wave_A.to_numpy()
    z=np.load(out/f'{r.quantity}_{r.bin}.npz')
    assert len(z['ids'])==r.N and np.array_equal(x,z['wave'])
    val,shift,width=fit(x,d.mean_flux.to_numpy())
    boot=np.array([fit(x,y)[0] for y in z['bootstrap']])
    high.loc[i,['ratio','ratio_p16','ratio_p84','shift','width','nfit','drop_top']]=[
        val,*np.nanpercentile(boot,[16,84]),shift,width,np.isfinite(boot).sum(),fit(x,d.mean_drop_top.to_numpy())[0]]
    print(r.quantity,r.bin,round(val,3),np.isfinite(boot).sum(),flush=True)
df=pd.concat([sd,high],ignore_index=True)
for key,col in [('logne','ratio'),('lo','ratio_p84'),('hi','ratio_p16')]:
    df[key]=np.interp(df[col],ratio[::-1],logn[::-1],left=np.nan,right=np.nan)
df.to_csv(out/'ne_physical_v3.csv',index=False)
print(df.groupby('sample')[['logne','lo','hi']].agg(['count','min','max']))

from plot_ne_physical_v3 import draw
draw(df)
draw(df,overlay=True)
