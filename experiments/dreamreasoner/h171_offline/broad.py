"""Link H119 choices to H115 until and including the first accepted swap.
No local vectors are inferred from the scalar winner margins."""
import os,hashlib,gzip,zipfile,orjson as js
from pathlib import Path
import pandas as pd,numpy as np
os.environ['CUDA_VISIBLE_DEVICES']=''
R=Path('out');O=R/'h171_offline';O.mkdir(exist_ok=True)
def read(path,digest):
    f=R/path
    assert hashlib.sha256(f.read_bytes()).hexdigest()==digest
    return pd.read_csv(f,low_memory=False)
a=read('h148_offline/outcomes.csv','fc8610691f356ff7b7953e17af346c894f5ae7f837960b02c9653317ff641af4')
h=read('h119_offline/input/h117_h17_checks.csv.gz','505a1caf248e3334f83333d160bf02aa10bc8dab15a2f879d085fbafac2e4f3b')
h=h.sort_values(['key','pass_id']).reset_index(drop=True)
assert len(h)==139632 and not h.duplicated(['key','pass_id']).any()
h['proposal']=(h.old!=h.local).astype(int)
assert (h['swap']==(h.proposal.eq(1)&h.margin.ge(.01))).all()
assert (h.new==np.where(h['swap'],h.local,h.old)).all()
h['before']=h.groupby('key')['swap'].cumsum()==h['swap']
h['initial']=h.before & h['swap'].eq(1)
h['change_gap']=100*(h.margin-h.gap)
h['late_flip']=h.changed_later.astype(float).where(h['swap']==1)
w=h.groupby('key').agg(events=('pass_id','size'),switched=('swap','sum'),proposal_share=('proposal','mean'),swap_share=('swap','mean'),change_gap=('change_gap','mean'),later_flip=('late_flip','mean'))
w[['proposal_share','swap_share','later_flip']]*=100
a=a.join(w,on='key')
assert (a.events.fillna(0)==a.checks).all() and (a.switched.fillna(0)==a.swaps).all()
first=h[h.initial].set_index('key')
a['first_margin']=100*a.key.map(first.margin)
a['first_gap']=100*a.key.map(first.gap)
a['first_flip']=100*a.key.map(first.late_flip)
a['first_distance']=(a.key.map(first.new)-a.key.map(first.old)).abs()
a['first_block']=a.key.map(first.block)
a['first_check_gap']=a.key.map(h.drop_duplicates('key').set_index('key').change_gap)
a['logchecks']=np.log1p(a.checks)
a['loglen']=np.log1p(a.length)
a.to_csv(O/'all_outcomes.csv',index=False)
h.drop(columns=['new_text','old_text']).to_csv(O/'all_checks.csv.gz',index=False,compression={'method':'gzip','mtime':0})
p=pd.read_csv(R/'h148_offline/panel.csv.gz')
matched=[];audit=[]
z=zipfile.ZipFile(Path.home()/'Downloads/h115_full.zip')
man=js.loads(z.read('manifest.json'))
checks={k:t for k,t in h[h.before].groupby('key')}
for r in a.merge(p[['uid','mode','role']],on=['uid','mode'],validate='1:1').itertuples():
    if r.role!='native' or r.key not in checks:continue
    k='traces/'+r.tag+'.jsonl.gz';raw=z.read(k)
    assert hashlib.sha256(raw).hexdigest()==man[k]
    data=list(map(js.loads,gzip.decompress(raw).splitlines()))
    x=checks[r.key];status='matched';count=0
    for i,e in enumerate(x.itertuples()):
        if i>=len(data):status='no_more_checks';break
        d=data[i];q=d['probs'];b=d['bf_probs'];a0=d['qpos'];t=d['tokens'];bt=d['bf_tokens'];hidden=d['hidden']
        j=hidden.index(a0);Q=max(q);gap=Q-sorted(q)[-2]
        if (d['block'],d['step'],d['n'],a0+d['block'],len(hidden),t[j])!=(e.block,e.step,e.pass_id,e.old,e.hidden,e.old_id) or abs(Q-e.top)>1e-8 or abs(gap-e.gap)>1e-8 or e.local-e.block not in hidden:
            status='prefix_disagrees';break
        f=min(range(len(b)),key=lambda i:(-b[i],i!=j,hidden[i]))
        g=hidden.index(e.local-e.block);c=g if e.swap else j
        bgap=max(b)-sorted(b)[-2]
        if not pd.isna(e.bf) and e.bf!=hidden[f]+e.block:status='bf_disagrees';break
        matched.append(dict(key=r.key,uid=r.uid,bench=r.bench,mode=r.mode,primary=r.primary,clean=r.clean,result=r.result,
            n=d['n'],state=d['state'],block=e.block,step=e.step,swap=int(e.swap),mismatch=int(j!=f),untied=int(min(gap,bgap,e.margin)>0),
            local=int(g==f),initial_match=int(j==f),final_match=int(c==f),net=int(c==f)-int(j==f),gain=100*(b[c]-b[j]),
            margin_gain=100*(abs(gap-bgap)-abs(e.margin-bgap)),qgap=100*gap,lgap=100*e.margin,bgap=100*bgap,
            kind='Same' if j==f else 'Pure' if all(t[l]==bt[l] for l in [j,f]) else 'Mixed',
            common=100*abs(np.mean(q)-np.mean(b)),relative=100*np.std(np.subtract(q,b)),first=int(i==0)))
        count+=1
    audit.append(dict(key=r.key,uid=r.uid,mode=r.mode,expected=len(x),matched=count,status=status))
pd.DataFrame(audit).to_csv(O/'prefix_audit.csv',index=False)
m=pd.DataFrame(matched)
m.to_csv(O/'prefix.csv.gz',index=False,compression={'method':'gzip','mtime':0})
print('all',len(h),'linked',len(m),'tasks',m.uid.nunique(),'swaps',m['swap'].sum(),pd.DataFrame(audit).status.value_counts())
print(m.groupby(['mode','bench']).agg(checks=('n','size'),swaps=('swap','sum'),net=('net','sum')))
