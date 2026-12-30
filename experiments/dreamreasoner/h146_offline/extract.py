"""Read the H1-82 snapshot, H17 ledger, H115 decision logs and H145 audit."""
import os,hashlib,json
from pathlib import Path
import numpy as np,pandas as pd
D=Path(__file__).resolve().parent
os.chdir(D)
R=D.parents[1]
S=next((R/'ResearchSnapshots').glob('DreamReasoner_H1_H82*/Experiments/aime2019_2026'))
hashes={}
def read(f,**kw):
 hashes[str(f.resolve().relative_to(R)).replace('\\','/')]=hashlib.sha256(f.read_bytes()).hexdigest()
 return pd.read_csv(f,low_memory=False,**kw)
def archived(id):
 return read(next(S.glob('dream_'+id+'/per_id.csv')))
def local(i,name):
 f=D.parent/('h%d_offline'%i)/name
 h=hashlib.sha256(f.read_bytes()).hexdigest()
 manifest=f.parents[len(Path(name).parts)-1]/'SHA256.txt'
 if manifest.exists():
    assert any(h in t and t.endswith(name) for t in manifest.read_text(encoding='utf-8-sig').splitlines()),name
 return read(f)
def save(x,k):x.to_csv(k,index=False,compression={'method':'gzip','mtime':0,'compresslevel':2} if k.endswith('gz') else None)
def quant(m):
 assert m.startswith(('qumix_k4v4','dllm_kvq_k4v4'))
 return 'Q' if m.startswith('qumix') else 'K'
hk=local(119,'input/h117_h17_checks.csv.gz')
assert len(hk)==139632 and (hk.swap==((hk.local!=hk.old)&(hk.margin>=.01))).all()
x=local(119,'results/traces.csv')
v=local(117,'input/catalog.csv')
g=local(117,'input/gates.csv.gz')
assert (g.top<=.60).all() and (g.gap<=.02000001).all() and (g.hidden>1).all()
assert (g.groupby('tag').size().reindex(v.tag,fill_value=0).values==v.gates.values).all()
assert v.tag.is_unique and not v[v.primary.eq(1)|v.training].duplicated(['uid','quant','platform']).any()
print('catalog',len(v),'checks',len(g))
def add_depth(d,k,n):
 d['pre']=d.block+32-d.hidden
 assert (d.block>=32).all() and d.hidden.between(2,32).all()
 d.sort_values([k,n],inplace=True)
 assert d.groupby(k).pre.diff().dropna().gt(0).all()
add_depth(hk,'key','pass_id');add_depth(g,'tag','n')
save(hk[['key','pass_id','pre','block','hidden','swap','old','new','old_id','gap','margin']],'checks_b.csv.gz')
save(g[['tag','n','block','pre','hidden','qpos','token','gap']],'checks_a.csv.gz')
cols=['tag','uid','quant','primary','training','platform','length','emitted','gates','sha256','complete','src','grade_conflict']
save(v[cols],'catalog.csv')
t=archived('h20*')
protocol=next(S.glob('dream_h20*/protocol.json'))
hashes[protocol.relative_to(R).as_posix()]=hashlib.sha256(protocol.read_bytes()).hexdigest()
pr=json.loads(protocol.read_bytes())
assert '4096' in pr['gate'] and pr['window']==32 and pr['margin']==.01 and pr['budget']==24576 and 'committed' in pr['gate']
assert t.signature.eq(pr['signature']).all() and t.split.eq(4096).all() and t.budget.eq(24576).all()
t['uid']='aime/'+t.id.astype(str);t['mode']=t['mode'].map(quant)
assert len(t)==332 and not t.duplicated(['uid','mode','arm']).any() and t.trace_sha.str.len().eq(64).all()
save(t[['uid','mode','arm','origin','changed','checks','length','correct','h17_changed','h17','control','trace_sha','reference_sha','trace','file','committed_positions','prefix_passes','late_passes']],'archive20.csv')
db={}
def put(uid,m,arm,src,length,ref,changes=None,checks=None,sha='',cond=False):
 k=(uid,quant(m))
 assert arm not in db.setdefault(k,{})
 assert 0<length<=24576,(uid,src,length)
 db[k][arm]=dict(src=src,length=int(length),ref=str(ref),changes=changes,checks=checks,sha=sha,cond=bool(cond))
for r in archived('h37*v2').itertuples():
 if r.ds=='aime' and r.mode!='bf16':
    put('aime/'+str(r.id),r.mode,'A','H37_native',r.length,r.extension if pd.notna(r.extension) else r.file,sha=r.trace_sha)
for r in archived('h17_recent*24576*').itertuples():
 put('aime/'+str(r.id),r.mode,'B','H17',r.length,r.trace,r.changed,r.checks,r.trace_sha)
for r in archived('h44*').itertuples():
 put('math/'+r.id,r.mode,'A','H44_'+r.source,r.length,r.key,cond=r.source=='reuse')
for r in archived('h43*').itertuples():
 put('math/'+r.id,r.mode,'B','H43_pre_rewind',r.length_before,r.key,r.h17_swaps,r.h17_checks,r.source_sha)
for bench,name in [('lcb','h23*'),('omni','omni30*')]:
 for r in archived(name).itertuples():
    if r.arm.endswith(('_control','_h17')):
        put(bench+'/'+str(r.id),r.arm,'B' if r.arm.endswith('_h17') else 'A',name[:-1],r.length,str(r.id)+'_'+r.arm,r.changed,r.checks,r.trace_sha)
for r in archived('h45*').itertuples():
 if r.origin=='H45' and r.arm.endswith(('_control','_h17')):
    put('omni/'+str(r.id),r.mode,'B' if r.arm.endswith('_h17') else 'A','H45_pre_rewind',r.length_before,r.key,r.swaps,r.checks,r.source_sha)
records=[]
for (uid,m),ab in db.items():
 doc=dict(uid=uid,mode=m,bench=uid.split('/')[0],platform='H200')
 for label,row in ab.items():
    doc.update({label+'_'+k:v for k,v in row.items()})
 records.append(doc)
q=pd.DataFrame(records)
p=q.merge(x[['uid','mode','key','length','checks','swaps','native','h17','clean','strict','grade_conflict','alignment','tag']],on=['uid','mode'],how='outer',validate='1:1')
b=p[p.key.notna()]
print('base',len(q),len(b),q.A_src.count(),q.B_src.count())
for f,u in [('B_length','length'),('B_checks','checks'),('B_changes','swaps')]:
 bad=b[~(b[f]==b[u])]
 print(f,'mismatch',len(bad),bad[['uid','mode',f,u]].head(3).to_dict('records'))
 assert bad.empty
assert len(b)==1714 and p.A_src.notna().all()
c=v[v.primary.eq(1)].rename(columns={'quant':'mode','tag':'a_tag','length':'a_logged'})
p=p.merge(c[['uid','mode','a_tag','a_logged','emitted','gates','complete','sha256','src']],how='outer',on=['uid','mode'],validate='1:1')
assert p.A_src.notna().all()
print('A length diffs',p.loc[p.a_tag.notna()&(p.a_logged!=p.A_length)].groupby(['src','bench']).size())
print('No B',p[p.key.isna()].groupby(['bench','mode']).size())
p['cohort']=np.where(p.key.notna(),'main','A_only')
p['conditional']=p.A_cond
for r in v[v.training].itertuples():
 record=dict(uid=r.uid,mode=r.quant,bench=r.bench,platform=r.platform,A_src=r.src,A_length=r.length,A_ref=r.tag,
             a_tag=r.tag,a_logged=r.length,emitted=r.emitted,gates=r.gates,complete=r.complete,sha256=r.sha256,src=r.src,cohort='training',conditional=False)
 records.append(record)
p=pd.concat([p,pd.DataFrame(records[len(q):])],ignore_index=True)
p['job']=p.platform+'|'+p.uid+'|'+p['mode']
assert p.job.is_unique
save(p.sort_values('job'),'inventory.csv')
Path('inputs.json').write_text(json.dumps(hashes,indent=2))
