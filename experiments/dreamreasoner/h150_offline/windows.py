"""Frozen native sequence. No outcome is used by detection or text feature extraction."""
from pathlib import Path
import pandas as pd,numpy as np,os,hashlib,json,re
from scipy.stats import betabinom
from tokenizers import Tokenizer
from regression import save
os.chdir(Path(__file__).parent)
cfg=json.loads(Path('protocol.json').read_text())
hashes=json.loads(Path('inputs.json').read_text())
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
tk=Path('tokenizer.json') if Path('tokenizer.json').is_file() else Path('../h100_offline/tokenizer.json')
for k,h in hashes.items():
 if k!='h115_full.zip':assert sha(tk if k=='tokenizer.json' else k)==h
tokenizer=Tokenizer.from_file(str(tk))
a=pd.read_csv('traces.csv')
g=pd.read_csv('gates.csv.gz',low_memory=False).sort_values(['tag','n'])
b=pd.read_csv('blocks.csv.gz')
z=np.load('tokens.npz',allow_pickle=False)
ids,off=z['ids'],z['offset']
assert (a.tag==z['tags']).all() and (np.diff(off)==a.length).all()
assert len(a)==1412 and len(g)==171953 and not g.duplicated(['tag','n']).any()
assert (g.groupby('tag').size().reindex(a.tag,fill_value=0).values==a.gates.values).all()
a['role']=np.select([a.training,a.primary.ne(1),a.src.isin(['H82','H94'])],['training','secondary','alternative'],'native')
a['grade']=a.role.eq('native')&~a.grade_conflict.eq(True)&~a.conditional.eq(True)&a.native.notna()
a['term']=a.native_terminal.fillna(0)>0
assert not a[a.grade].duplicated(['uid','quant']).any()
a['row']=np.arange(len(a))
g['v']=g.label.isin([1,3]).astype(int)
g['i']=g.groupby('tag').cumcount()+1
g['sum']=g.groupby('tag').v.cumsum()
g['depth']=g.block+32-g.hidden
save(g[['tag','n','block','i','depth','label','v']],'checks.csv.gz')
g['origin']=g.groupby('tag').depth.shift(15)
r=g[(g.i>=48)&(g.i%16==0)][['tag','i','depth','block','sum','origin']].copy()
r['past']=g.groupby('tag')['sum'].shift(16).loc[r.index].astype(int)
r['count16']=r['sum']-r.past
r['mu']=(r.past+.5)/(r.i-16+1)
r['obs']=r.count16/16
r['excess']=r.obs-r.mu
r['tail']=betabinom.sf(r.count16-1,16,r.past+.5,r.i-16-r.past+.5)
r['alert']=(r['tail']<=cfg['cutoff'])&(r.excess>0)
r['logdepth']=np.log1p(r.depth)
r['rate']=r['sum']/r.i
r['span']=r.depth-r.origin+1
r=r.merge(a[['tag','row','length']],on='tag',validate='m:1')
r['begin']=r.block+32
r['last']=r.begin+256
r['has_text']=(r.block>=256)&(r['last']<=r.length)
# No use of the partially exposed current block. Features for previous and following 8 complete blocks.
metrics=['changes','opportunities','writes','passes','tokens']
for sign,name in [(-1,'before'),(1,'after')]:
 t=b.groupby('tag')[metrics]
 vals=sum((t.shift(-j*sign,fill_value=0) for j in range(1,9)))
 part=b[['tag','block']].copy()
 part[name+'_rev']=vals.changes/vals.opportunities.replace(0,np.nan)
 part[name+'_write']=vals.writes/vals.tokens.replace(0,np.nan)
 part[name+'_speed']=vals.passes/vals.tokens.replace(0,np.nan)
 part[name+'_nt']=vals.tokens
 r=r.merge(part,on=['tag','block'],validate='m:1')
assert (r[r.has_text][['before_nt','after_nt']]==256).all().all()
cues=re.compile(r"\b(?:wait|hold on|actually|on second thought|that(?:'s| is) (?:wrong|incorrect)|i (?:made a mistake|was wrong)|let(?:'s| us| me) (?:rethink|reconsider|start over|try again)|doesn['’]t work|cannot be right|that's not right|we (?:made a mistake|were wrong))\b",re.I)
pivot=re.compile(r'\b(?:alternatively|another (?:way|approach|method|strategy)|different (?:way|approach|method|strategy)|instead|try something else|start (?:again|over))\b',re.I)
def text_feats(seg):
 seq=seg.tolist()
 txt=tokenizer.decode(seq,skip_special_tokens=False)
 grams=list(zip(seq,seq[1:],seq[2:],seq[3:]))
 words=set(re.findall(r"[a-zA-Z]{4,}",txt.lower()))
 numbers=set(re.findall(r"\b\d+(?:\.\d+)?\b",txt))
 return [int(bool(cues.search(txt))),int(bool(pivot.search(txt))),1-len(set(grams))/len(grams)],words,numbers
rows=[]
for j in r[r.has_text].itertuples():
 k=off[j.row]+j.block
 before,wb,nb=text_feats(ids[k-256:k])
 after,wa,na=text_feats(ids[k+32:k+288])
 def dist(a,b):return 1-len(a&b)/len(a|b) if a|b else np.nan
 rows.append([j.Index]+before+after+[dist(wb,wa),dist(nb,na)])
v=pd.DataFrame(rows,columns=['idx']+[w+'_'+m for w in ['before','after'] for m in ['cue','pivot','repeat']]+['lexical','numbers']).set_index('idx')
r=r.join(v)
for m in ['rev','write','speed','cue','pivot','repeat']:
 r.loc[~r.has_text,['before_'+m,'after_'+m]]=np.nan
 r['d_'+m]=r['after_'+m]-r['before_'+m]
save(r.drop(columns=['row']),'windows.csv.gz')
a['windows']=a.tag.map(r.groupby('tag').size()).fillna(0).astype(int)
assert (a.windows==(a.gates//16-2).clip(lower=0)).all()
save(a.drop(columns=['row']),'inventory.csv')
save(a.groupby(['role','platform','quant','grade','bench']).agg(traces=('tag','size'),gates=('gates','sum'),windows=('windows','sum'),sufficient=('windows',lambda x:(x>0).sum())).reset_index(),'coverage.csv')
print('Windows',len(r),'text',len(v),'alerts',r.alert.sum(),flush=True)
print(a.groupby(['role','grade','quant']).agg(n=('tag','size'),eligible=('windows',lambda x:(x>0).sum()),windows=('windows','sum')))
