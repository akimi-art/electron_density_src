"""Create a compact visual review and a searchable offline gallery."""
from dr4_sii import out, model, mid, lines, np, pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
df=pd.read_csv(out/'fits.csv')
df['weak_sn']=np.minimum(df.F6718/df.err6718,df.F6732/df.err6732)
def noise_scale(key):
    with np.load(out/(key+'.npz')) as t:
        return np.median(t['e'])*np.sqrt(2*np.sqrt(np.pi)*3*np.median(np.diff(t['x'])))
df['error_factor']=df[['err6718','err6732']].max(axis=1)/df.target.map(noise_scale)
df['check']=((df.error_factor>10) | df.boundary | (df.n_mc<450) | (df.peak_res>5) | (df.sigma<1.5))
df['review']=''
for g,t in df.groupby('grating'):
    for label,subset in [('S/N >= 5',t[~t.check & (t.weak_sn>=5)]),
                         ('2 to 5',t[~t.check & t.weak_sn.between(2,5)]),
                         ('S/N < 2',t[~t.check & (t.weak_sn<2)]),
                         ('Boundary',t[t.boundary]),('Residual',t[~t.boundary])]:
        subset=subset[df.loc[subset.index,'review']=='']
        if len(subset):
            i=subset.peak_res.idxmax() if label=='Residual' else subset.sample(1,random_state=42).index[0]
            df.loc[i,'review']=label
df.to_csv(out/'review.csv',index=False)
print(df.groupby('grating').agg({'check':'sum','boundary':'sum','n_mc':'min'}),df.review.value_counts())
folder=out/'plots'
folder.mkdir(exist_ok=True)
fig,(ax,r)=plt.subplots(2,1,figsize=(8,4),sharex=True,gridspec_kw={'height_ratios':[3,1]})
fig.subplots_adjust(left=.12,right=.97,hspace=.08,bottom=.15,top=.85)
page=['''<!doctype html><meta charset="utf-8"><title>DR4 | [S II]</title>
<style>body{background:#f2f5f7;color:#153148;font:16px system-ui;margin:3%}header{position:sticky;top:0;background:#f2f5f7;padding:10px 0}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,540px),1fr));gap:14px}img{width:100%}input,select{padding:8px}a{color:#176576}</style>
<h2>JADES DR4　[S II]　5pix</h2>
青は観測値と±1σ、赤はモデル、破線は一次連続光、下段は標準化残差。S/N は2本のうち低い方。<br>
要確認の目安はMC誤差が幅3 Åでの概算の10倍超、速度・幅の境界、σ &lt; 1.5 Å、最大絶対残差 &gt; 5σ、またはMC成功率90%未満。除外条件ではありません。
<header><select id="mode"><option value="pick">代表例</option><option value="check">要確認</option><option value="">全件</option></select>
<input id="q" placeholder="ID / G395M など"><span id="count"></span></header><main>''']
for a in df.sort_values(['review','grating'],ascending=False).itertuples():
    path='plots/'+a.target+'.png'
    with np.load(out/(a.target+'.npz')) as data:
        x,y,e,p=[data[k] for k in ('x','y','e','p')]
    ax.clear();r.clear()
    xx=np.linspace(6650,6800,900)
    ax.errorbar(x,y,e,fmt='.-',lw=.8,color='#226999',ecolor='#94bed4')
    ax.plot(xx,model(xx,*p),color='#c34026',lw=1.8)
    ax.plot(xx,p[4]+p[5]*(xx-mid),'--',color='#627877')
    for l in lines:ax.axvline(l,color='#938775',lw=.7,ls=':')
    r.axhspan(-2,2,color='#e6eef1')
    r.axhline(0,color='#597788',lw=.7)
    r.plot(x,(y-model(x,*p))/e,'.-',lw=.7,color='#193b51')
    r.set(xlim=(6650,6800),xlabel='Rest wavelength (Å)',ylabel='Res. / err')
    ax.set_ylabel('Rest-frame density (10⁻¹⁹ cgs / Å)')
    ax.set_title(f'{a.target}   |   {a.grating}    z={a.z:.4f}    {a.review}\nS/N={a.weak_sn:.1f}     dv={a.dv:.0f} km/s     σ={a.sigma:.2f} Å     χ²/ν={a.chi2red:.2f}     MC={a.n_mc}/500',fontsize=11)
    fig.savefig(out/path,dpi=100)
    page.append(f'<article data-tags="{"pick" if a.review else ""} {"check" if a.check else ""}">{a.target} · {a.grating} · {a.review} {"⚑" if a.check else ""}<a href="{path}"><img loading="lazy" src="{path}"></a></article>')
page.append('''</main><script>
function filter(){let n=0;for(let a of document.querySelectorAll('article')){
a.hidden=!(a.dataset.tags.includes(mode.value)&&a.textContent.toLowerCase().includes(q.value.toLowerCase()));if(!a.hidden)n++}
document.getElementById('count').textContent=' '+n+' 件'}
mode.onchange=q.oninput=filter;filter()</script>''')
(out/'review.html').write_text('\n'.join(page))
