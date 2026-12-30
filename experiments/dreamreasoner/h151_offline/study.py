from pathlib import Path
import pandas as pd,numpy as np,os
from scipy.stats import t as student,binomtest
from scipy.optimize import linear_sum_assignment
from tokenizers import Tokenizer
os.chdir(Path(__file__).parent)
B=Path('../h150_offline')
tk=Tokenizer.from_file(str(B/'tokenizer.json'))
f=np.load(B/'tokens.npz');ids=f['ids'];o=f['offset']
T={k:ids[o[i]:o[i+1]].tolist() for i,k in enumerate(f['tags'])}
d=pd.read_csv('cases.csv')
d['class']=np.select([d.loss==0,d.reason.notna(),d.kind=='loop',d.kind.str.startswith('same'),d.kind=='unfinished'],['retained','located','loop','review','unfinished'],'unresolved')
d['ref']=np.floor(np.log2(d.bf_len)).astype(int)
G=pd.read_csv(B/'checks.csv.gz');G=G[G.tag.isin(d.tag)].copy()
G['pure']=G.label.eq(2).astype(int);G['mixed']=G.label.eq(3).astype(int)
G['only']=G.label.eq(1).astype(int)
assert (G.v==G.mixed+G['only']).all()
blocks=pd.read_csv(B/'blocks.csv.gz')
bs=blocks.groupby('tag').block.min().to_dict()
p=pd.read_csv(B/'panel.csv.gz')
starts=p[p.event].set_index('tag').block.to_dict()
G=G.sort_values(['tag','n'])
def holm(s):
 v=s.to_numpy();ix=v.argsort()
 return np.minimum(1,np.maximum.accumulate(v[ix]*np.arange(len(v),0,-1)))[np.argsort(ix)]
def save(a,name):pd.DataFrame(a).to_csv(name+'.csv',index=False,float_format='%.10g')
def beta(x,y,ctrl):
 X=np.column_stack([x,np.ones(len(y)),ctrl])
 inv=np.linalg.pinv(X)
 b=inv@y
 e=y-X@b
 h=np.einsum('ij,ji->i',X,inv)
 se=np.linalg.norm(inv[0]*e/(1-h))
 tval=student.ppf(.975,len(y)-np.linalg.matrix_rank(X))
 return dict(diff=b[0],lo=b[0]-tval*se,hi=b[0]+tval*se,p=2*student.sf(abs(b[0]/se),len(y)-np.linalg.matrix_rank(X)))
features=['v','pure','mixed','only']
panel=[];res=[]
for j in ['whole','gate16','gate32','gate64','gate128','tok512','tok1024','tok2048','tok4096']:
 w=G.copy()
 if j.startswith('gate'):w=w[w.i<=int(j[4:])]
 if j.startswith('tok'):w=w[w.block+32<=int(j[3:])]
 a=d.merge(w.groupby('tag')[features].sum().join(w.groupby('tag').size().rename('n')).join(w.groupby('tag').depth.max().rename('depth')).reset_index(),on='tag',how='left')
 if j.startswith('gate'):a=a[a.n==int(j[4:])]
 if j.startswith('tok'):a=a[a.length>=int(j[3:])]
 a['time']=j
 panel.append(a[['tag','uid','q','class','bench','loss','time','n','depth','length','bf_len']+features])
 for q in 'QK':
    for scope in ['all','finished','no_math']:
        t=a[(a.q==q)&(a.n>0)].copy()
        if scope=='finished':t=t[t['class'].isin(['located','unresolved','retained'])&t.length.lt(24576)]
        if scope=='no_math':t=t[t.bench!='math']
        # Only benchmarks containing each outcome, no extrapolation across missing cells.
        t=t[t.groupby('bench').loss.transform('nunique')==2]
        if min(t.loss.sum(),len(t)-t.loss.sum())<8:continue
        assert t.uid.is_unique
        for feat in features:
            y=t[feat].values/t.n.values*100
            l=t.loss.values.astype(bool)
            ctrl=[pd.get_dummies(t.bench,drop_first=True,dtype=float),np.log(t.bf_len)]
            if j.startswith('gate'):ctrl.append(np.log1p(t.depth))
            else:ctrl.append(np.log(t.n))
            res.append(dict(scope=scope,q=q,time=j,feat=feat,lost=l.sum(),kept=(~l).sum(),raw_lost=y[l].mean(),raw_kept=y[~l].mean(),**beta(l.astype(float),y,np.column_stack(ctrl))))
z=pd.DataFrame(res);z['family']=np.where((z.scope=='all')&z.time.isin(['gate16','gate32','gate64','gate128'])&z.feat.isin(['v','pure']),'main16',z.scope+'_other')
z['holm']=z.groupby('family').p.transform(holm);z['holm_all']=holm(z.p)
save(z,'effects');save(pd.concat(panel),'prefixes')
print(z.query('family=="main16" or (scope=="all" and feat=="v" and time=="whole")')[['time','q','feat','lost','kept','raw_lost','raw_kept','diff','p','holm']].round(4).to_string(index=False))
print('sensitivity',z[z.holm<.05][['scope','q','time','feat','p','holm']].head(12))
# Local comparisons using fixed blocks. Current block and all future data excluded in pre features.
g={k:v for k,v in G.groupby('tag')}
bl={k:v for k,v in blocks.groupby('tag')}
def at(k,block):
 a=g.get(k,G.iloc[:0]);b=bl[k]
 v={'alert_before':starts.get(k,np.inf)<block}
 for name,lo,hi in [('prior',-999999,block),('last8',block-256,block),('here',block,block+32),('next8',block+32,block+288)]:
    w=a[(a.block>=lo)&(a.block<hi)]
    u=b[(b.block>=lo)&(b.block<hi)]
    v[name+'_n']=len(w)
    for col in features:v[name+'_'+col]=int(w[col].sum())
    v[name+'_rev']=u.changes.sum()/max(1,u.opportunities.sum())
    v[name+'_blocks']=len(u)
    v[name+'_tokens']=u.tokens.sum()
 return v
d=d.set_index('tag',drop=False)
C=d[d.loss==0]
L=d[d.anchor.notna()].copy()
L['index']=L.tag.map(bs)
L['index']=((L.block-L['index'])//32).astype(int)
# For correct counterpart on the same task, locate the analogous operation manually.
counterparts={'base_134_K':r'\boxed{116}','base_150_K':'603-3+1=601','ext_00243_K':'2.54020','ext_00272_K':'person_of_bib[bib] = idx + 1','ext_00305_K':'grid[i][j] = v','ext_00549_K':'pos = bisect.bisect_left','base_125_Q':'the residues modulo','base_178_K':'is necessary','base_181_Q':'628.318530717958','ext_00537_K':'candidates.sort(reverse=True)','ext_01130_Q':'is attainable'}
rows=[]
for k,m in counterparts.items():
 text=tk.decode(T[k],skip_special_tokens=False)
 assert m in text,(k,m)
 st=text.rindex(m);idx=len(tk.encode(text[:st],add_special_tokens=False))
 idx=min(idx,len(T[k])-1)
 while len(tk.decode(T[k][:idx],skip_special_tokens=False))>st:idx-=1
 while len(tk.decode(T[k][:idx+1],skip_special_tokens=False))<=st:idx+=1
 block=bs[k]+32*((idx-bs[k])//32)
 rows.append(dict(tag=k,uid=d.at[k,'uid'],q=d.at[k,'q'],operation=m,anchor=idx,block=block,**at(k,block)))
save(rows,'counterparts')
assert set(C.uid)&set(L[L.reason.notna()].uid)==set(d.loc[list(counterparts)].uid)
L=L.join(pd.DataFrame([at(k,r.block) for k,r in L.iterrows()],index=L.index))
save(L,'located')
print(L.groupby(['class','q']).agg(n=('tag','size'),al=('alert_before','sum'),checks=('prior_n','sum'),v=('prior_v','sum'),here=('here_v','sum')))
# One-to-one matching within quantizer, benchmark, event type. Avoid reuse of a control within a contrast.
pairs=[];stats=[]
rng=np.random.default_rng(151)
for (kind,q),a in L.groupby(['class','q']):
 these=[]
 for bench,w in a.groupby('bench'):
    c=C[(C.bench==bench)&(C.q==q)]
    if not len(c):continue
    ends=32*w['index'].to_numpy()[:,None]+c.tag.map(bs).to_numpy()[None,:]
    diff=abs(np.log2(w.bf_len.to_numpy()[:,None]/c.bf_len.to_numpy()[None,:]))
    cost=np.where((ends+32<=c.length.to_numpy()[None,:])&(diff<=1),diff,1e6)
    ii,jj=linear_sum_assignment(cost)
    for i,j in zip(ii,jj):
        if cost[i,j]>1:continue
        s=w.iloc[i];ctrl=c.iloc[j];end=ends[i,j]
        vals=at(ctrl.tag,end)
        row=dict(group=kind,q=q,bench=bench,tag=s.tag,control=ctrl.tag,block_lost=s.block,block_kept=end,bf_lost=s.bf_len,bf_kept=ctrl.bf_len)
        for key in vals:row['lost_'+key]=s[key];row['kept_'+key]=vals[key]
        these.append(row);pairs.append(row)
 pairsdf=pd.DataFrame(these)
 for part in ['prior','last8','here']:
    for col in ['v','pure','rev']:
        v=pairsdf.copy()
        for side in ['lost','kept']:
            prefix=side+'_'+part+'_'
            v[side]=v[prefix+col] if col=='rev' else v[prefix+col]/v[prefix+'n'].replace(0,np.nan)
        v=v.dropna(subset=['lost','kept'])
        if len(v)<4:continue
        delta=100*(v.lost-v.kept).to_numpy()
        obs=delta.mean()
        null=(rng.choice([-1,1],(50000,len(v)))*delta).mean(1)
        stats.append(dict(group=kind,q=q,part=part,metric=col,n=len(v),lost=v.lost.mean()*100,kept=v.kept.mean()*100,diff=obs,p=(1+(abs(null)>=abs(obs)-1e-10).sum())/50001))
save(pairs,'pairs')
z=pd.DataFrame(stats);z['holm']=holm(z.p);save(z,'matched')
print(z.query('metric=="v" or holm<.05').round(3).to_string(index=False))
print('matched',pd.DataFrame(pairs).groupby(['group','q']).size())
