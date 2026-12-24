"""Crossmatch literature to DR4. Run after dr4_nii_bpt.py."""
import gzip,io,re
from pathlib import Path
import pandas as pd
import numpy as np
from astropy.io import fits
from astropy.coordinates import SkyCoord
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator

root=Path(__file__).resolve().parents[2]
out=root/'results/figure'
base=root/'data/data_JADES'
src=base/'agn_literature'
d=pd.read_csv(out/'dr4_nii_bpt.csv').set_index('Unique_ID')
obs=fits.getdata(base/'JADES_DR4/catalog/Combined_DR4_external_v1.2.1.fits',1)
for k in ['RA_TARG','Dec_TARG','PID','NIRSpec_ID']:
    d[k]=pd.Series(obs[k].astype(float),index=obs['Unique_ID'].astype(str)).loc[d.index]
sky=SkyCoord(d.RA_TARG,d.Dec_TARG,unit='deg')
records=[]
def add(uid,method,ref,identifier,z,status,detail,sep=np.nan):
    records.append(dict(Unique_ID=uid,method=method,reference=ref,source_id=identifier,z_ref=z,status=status,diagnostic=detail,sep_arcsec=sep))
for r in pd.read_csv(out/'dr4_maiolino24_matches.csv').itertuples():
    add(r.Unique_ID,'Broad','Maiolino+24',r.ID_Maiolino,r.z_lit,'tentative' if r.tentative else 'reported','BLR',r.offset_arcsec)
tent=False
for line in (src/'census.txt').read_text().split('Object ID R.A. Dec z')[-1].split('Table 2. Summary')[0].splitlines():
    if line.startswith('Tentative'):tent=True
    if not re.match(r'G[NS]-\d+ \d+\.',line):continue
    key,ra,de,z=line.split()[:4]
    sep=sky.separation(SkyCoord(float(ra),float(de),unit='deg')).arcsec
    for i in np.where(sep<.2)[0]:
        status='tentative' if tent else 'reported'
        if abs(d.z_Spec.iloc[i]-float(z))>.01:status='review'
        add(d.index[i],'Broad','Juodzbalis+25',key,float(z),status,'BLR',sep[i])
for line in (src/'scholtz.txt').read_text().splitlines():
    m=re.match(r'JADES-NS-GS(\d+) (1210|3215) ([\d.]+) (.*?) \d',line)
    if not m:continue
    n,pid,z,method=m.groups()
    a=d[(d.NIRSpec_ID==int(n))&(d.PID==int(pid))]
    for uid,r in a.iterrows():
        status='tentative' if '*' in method else 'reported'
        if method=='N2-BPT':status='N2-only'
        if abs(r.z_Spec-float(z))>.03:status='review'
        add(uid,'Narrow','Scholtz+25',n,float(z),status,method)
for line in (src/'matthee.txt').read_text().splitlines():
    if not re.match(r'GOODS-[NS]-\d+ \d+:',line):continue
    key,ra,de,z=line.replace('–','-').split()[:4]
    sep=sky.separation(SkyCoord(ra,de,unit=('hourangle','deg'))).arcsec
    for i in np.where(sep<.2)[0]:
        status='reported' if abs(d.z_Spec.iloc[i]-float(z))<.01 else 'review'
        add(d.index[i],'Broad','Matthee+24',key,float(z),status,'BL Halpha',sep[i])
for name,ref in [('cdfn2msnew','Xue+16'),('chandfs7ms','Luo+17')]:
    raw=gzip.open(src/(name+'.gz'),'rt').read()
    cols=raw.split('line[1] = ')[1].splitlines()[0].split()
    cat=pd.read_csv(io.StringIO(raw.split('<DATA>')[1].split('<END>')[0]),sep='|',names=cols+['end'])
    print(name,cat.groupby(['source_sample','broad_type']).size())
    for _,r in cat[cat.broad_type=='AGN'].iterrows():
        for prefix in ['candels','goodsn','goodss','oir','tenis','wfi','vla']:
            if pd.notna(r.get(prefix+'_ra')):break
        else:continue
        c=SkyCoord(r[prefix+'_ra'],r[prefix+'_dec'],unit='deg')
        sep=sky.separation(c).arcsec
        for i in np.where(sep<.5)[0]:
            sz=r.get('spec_redshift',r.get('spect_redshift'))
            z=d.z_Spec.iloc[i]
            status='reported' if abs(r.redshift-z)/(1+z)<(.01 if pd.notna(sz) else .1) else 'review'
            add(d.index[i],'X-ray',ref,str(r.source_sample)+str(r.iloc[1]),r.redshift,status,prefix,sep[i])
matches=pd.DataFrame(records).join(d[['z_Spec','Nishigaki','in_SDSS_axes','BPT_CLASS_Ka03']],on='Unique_ID')
# Leave ambiguous X-ray counterpart associations for manual review.
xr=matches.method.eq('X-ray')
amb=matches.duplicated(['reference','source_id'],keep=False)
matches.loc[xr&amb,'status']='review'
print(matches.groupby(['reference','status']).size())
print(matches[matches.status=='review'].to_string(index=False))
matches.to_csv(out/'dr4_agn_matches.csv',index=False)
methods=['Broad','Narrow','X-ray']
for k in methods:
    sub=matches[matches.method==k]
    d[k]=d.index.isin(sub[sub.status=='reported'].Unique_ID)
    d[k+'_tent']=~d[k]&d.index.isin(sub[sub.status=='tentative'].Unique_ID)
d['N2_only']=d.index.isin(matches[matches.status=='N2-only'].Unique_ID)
d['n_methods']=d[methods].sum(axis=1)
d.to_csv(out/'dr4_agn_flags.csv')
for mask in [d.Nishigaki,d.Nishigaki.notna()]:
    for v in [mask,mask&(d.BPT_CLASS_Ka03!=3),mask&d.in_SDSS_axes,mask&d.in_SDSS_axes&(d.BPT_CLASS_Ka03==0)]:
        print(len(d[v]),d.loc[v,methods].sum().tolist(),(d.loc[v,'n_methods']>0).sum(),d.loc[v,[k+'_tent' for k in methods]].sum().tolist())
print(d.loc[d.n_methods>1,methods])

plt.rcParams.update({'font.family':'STIXGeneral','mathtext.fontset':'stix','font.size':19})
sf_color, agn_color, background_color = '#BE5851', '#245883', '#B4B4B4'
styles={'Broad':('*',235),'Narrow':('^',105),'X-ray':('D',78)}
def points(ax,g,small,wide=False,marker_scale=1):
    g=g[g.BPT_CLASS_Ka03!=3] if wide else g[g.in_SDSS_axes]
    for k,(c,size,opacity) in enumerate([(sf_color,21,.74),(background_color,14,.66)]):
        a=g[g.BPT_CLASS_Ka03==k]
        ax.scatter(a.log_N2Ha,a.log_O3Hb,c=c,s=size*marker_scale**2*(.66 if small else 1),lw=0,alpha=opacity)
    # One symbol per target, with broad lines first. Keep all flags in the CSV.
    marked=np.zeros(len(g),dtype=bool)
    for k,(marker,size) in styles.items():
        a=g[g[k] & ~marked]
        marked |= g[k].to_numpy()
        ax.scatter(a.log_N2Ha,a.log_O3Hb,s=size*marker_scale**2*(.58 if small else 1),marker=marker,
                   facecolors=agn_color,edgecolors='white',lw=.85,zorder=5)
    left,right,bottom,top=(-3.1,3,-3.6,3.1) if wide else (-2,.5,-1.5,1.5)
    u=np.linspace(left,.04,1500)
    ax.plot(u,.61/(u-.05)+1.30,color='k',lw=1.6 if small else 2)
    ax.axis((left,right,bottom,top))
    ax.tick_params(which='both',direction='in',top=True,right=True,length=5)
    ax.tick_params(which='major',labelsize=15 if small else 21,length=7)
    for axis in (ax.xaxis,ax.yaxis):
        axis.set_minor_locator(MultipleLocator(.1))
        axis.set_major_locator(MultipleLocator(1 if wide else .5))

def legend(ax,title,small=False):
    handles=[Line2D([],[],marker='o',color=c,ls='',label=l) for c,l in
             [(sf_color,'Star-forming side'),(background_color,'AGN / composite side')]]
    handles.append(Line2D([],[],color='k',label='Kauffmann+03'))
    broad='Maiolino+24, Juodžbalis+25'
    if title!='Nishigaki':
        broad='Maiolino+24, Matthee+24\nJuodžbalis+25'
    labels={'Broad':'Broad-line AGN\n'+broad,
            'Narrow':'Narrow-line candidate\nScholtz+25',
            'X-ray':'Chandra AGN match\nXue+16 (N), Luo+17 (S)'}
    for k,(m,size) in styles.items():
        handles.append(Line2D([],[],marker=m,ls='',mfc=agn_color,mec=agn_color,ms=15 if k=='Broad' else 10,
                              label=labels[k]))
    if not small:
        ax.text(.025,.97,title,transform=ax.transAxes,va="top",fontsize=19)
    handles = [handles[0], *handles[3:], handles[1], handles[2]]
    ax.legend(handles=handles,title=title if small else None,title_fontsize=17,
              loc='center' if small else 'lower left',frameon=False,fontsize=15 if small else 16,
              handlelength=1.5,handletextpad=.55,labelspacing=.27)

xlabel=r'$\log([\mathrm{N\,II}]\lambda6584/\mathrm{H}\alpha)$'
ylabel=r'$\log([\mathrm{O\,III}]\lambda5007/\mathrm{H}\beta)$'
def save(fig,name):
    for ext in ['png','pdf']:fig.savefig(out/(name+'.'+ext),dpi=210)
    plt.close(fig)
for title,group,stem in [('Nishigaki',d[d.Nishigaki],'dr4_nishigaki_agn'),('JADES DR4 (all)',d,'dr4_all_agn')]:
    marker_scale = 1.15 if title == "Nishigaki" else 1.0
    for wide in [False,True]:
        fig,ax=plt.subplots(figsize=(10,9),layout='constrained')
        points(ax,group,False,wide,marker_scale)
        ax.set_xlabel(xlabel,fontsize=30)
        ax.set_ylabel(ylabel,fontsize=30)
        legend(ax,title)
        save(fig,stem+('_full' if wide else ''))
    fig,axs=plt.subplots(2,4,figsize=(15,8.4),sharex=True,sharey=True,layout='constrained')
    edges=[0,1,2,3,4,5,6,8]
    for ax,lo,hi in zip(axs.flat,edges,edges[1:]):
        g=group[(group.z_Spec>lo)&(group.z_Spec<=hi)&(group.BPT_CLASS_Ka03!=3)]
        points(ax,g,True,marker_scale=marker_scale)
        ax.set_title(rf'${lo}<z\leq {hi}$',fontsize=26)
        ax.text(.04,.045,f'N = {len(g)}\nAGN side: {(g.BPT_CLASS_Ka03==1).mean():.1%}',transform=ax.transAxes,fontsize=17)
    axs.flat[-1].axis('off')
    legend(axs.flat[-1],title,True)
    fig.supxlabel(xlabel,fontsize=27)
    fig.supylabel(ylabel,fontsize=27)
    save(fig,stem+'_zbins')
