"""Collect verified block histories, BF16 forecasts and matched natural/forced outputs."""
from pathlib import Path
import orjson as js,hashlib,zipfile,gzip,shutil
import pandas as pd
from tokenizers import Tokenizer
D=Path(__file__).resolve().parent
def sha(x):return hashlib.sha256(x).hexdigest()
refs={}
def src(h,k):
    folder=D.parent/f'h{h}_offline'
    man={s[66:]:s[:64] for s in (folder/'SHA256.txt').read_text(encoding='utf-8-sig').splitlines()}
    f=folder/k
    assert sha(f.read_bytes())==man[k]
    refs[str(h)+'/'+k]=man[k]
    return f
for k in ['blocks.jsonl.gz','control.jsonl.gz','controlled.csv','timing.csv']:
    shutil.copyfile(src(135,k),D/k)
x=pd.read_csv(D/'timing.csv')
t=pd.read_csv(src(123,'input/branches.csv.gz'))
q=t[t.source.str.startswith('H94_')]
assert len(q)==185 and q.fid.nunique()==37
q[['id','fid','source','goldA','goldB','delta']].to_csv(D/'extra_contrasts.csv',index=False)
a=t[~t.source.str.startswith('H94_')].set_index('id')
b=pd.read_csv(src(133,'events.csv')).set_index('row')
out=[]
for r in x.itertuples():
    if r.source=='H131':
        v=b.loc[int(r.row)];ta,tb=v.teacher_a,v.teacher_b
    else:
        v=a.loc[r.id];ta,tb=v.bf_tA,v.bf_tB
    assert (r.left,r.right,r.ln,r.rn,r.uid,r.mode,r.kind)==(v.left,v.right,v.ln,v.rn,v.uid,v['mode'],v.kind)
    if pd.notna(ta):assert ('Pure' if (ta,tb)==(r.a_initial,r.b_initial) else 'Mixed')==r.kind
    else:assert r.kind=='unknown'
    out.append(dict(id=r.id,bf_a=ta,bf_b=tb))
pd.DataFrame(out).to_csv(D/'teacher.csv',index=False)
path=Path.home()/'Downloads/h123a.zip'
assert sha(path.read_bytes())==js.loads(src(135,'sources.json').read_bytes())['h123a.zip']
refs[path.name]=sha(path.read_bytes())
dec=Tokenizer.from_file(str(src(100,'tokenizer.json')))
def decode(x):return dec.decode(x,skip_special_tokens=False)
vocab=set()
for k in ['blocks.jsonl.gz','control.jsonl.gz']:
    for row in map(js.loads,gzip.open(D/k)):
        for path0 in ([row['steps']] if type(row)==dict else row[1:]):
            for h,t,p,c,w,q0 in path0:vocab.update(t+w)
vocab.update(int(x) for r in out for x in [r['bf_a'],r['bf_b']] if pd.notna(x))
(D/'vocab.json').write_bytes(js.dumps({str(i):decode([i]) for i in sorted(vocab)}))
c=pd.read_csv(D/'controlled.csv').set_index('id')
prior=D.parent/'h123a_analysis/arms.csv'
refs['h123a_analysis/arms.csv']=sha(prior.read_bytes())
u=pd.read_csv(prior).set_index(['fid','arm'])
res=[];windows=[]
with zipfile.ZipFile(path) as z:
    for s in z.read('SHA256.txt').decode().splitlines():assert sha(z.read(s[66:]))==s[:64]
    plan={j['fid']:j for j in js.loads(z.read('plan.json'))['plan']}
    for r in x[x.source=='H94'].itertuples():
        f=r.fid;j=plan[f];bl=int(r.bl);assert j['block']==bl
        for arm in 'ABCE':
            k=f'results/{f}_{arm}/'
            m=js.loads(z.read(k+'meta.json'));v=z.read(k+'result.json')
            assert sha(v)==m['result_sha']
            seq=js.loads(v)['token_ids'];pr=u.loc[f,arm]
            assert m['length']==len(seq)==pr.length and pr.score==c.at[r.id,arm] and m['eos']==pr.eos
            target=r.B if arm in 'AE' else r.A
            assert seq[bl+target]==c.at[r.id,arm+'_written']
            pos=bl+target
            res.append(dict(id=r.id,arm=arm,n=len(seq),eos=int(m['eos']),score=int(pr.score),reason=pr.reason,
                pred=m['pred'],gold=j['gold'],sha=m['result_sha'],prior=decode(seq[max(0,bl-32):bl]),
                before=decode(seq[bl:pos]),token=decode([seq[pos]]),after=decode(seq[pos+1:bl+32]),
                next_text=decode(seq[bl+32:bl+128]),tail=decode(seq[-72:])))
            windows.append([r.id,arm,seq[bl:]])
pd.DataFrame(res).to_csv(D/'arms.csv',index=False)
(D/'suffix.jsonl.gz').write_bytes(gzip.compress(b''.join(js.dumps(r)+b'\n' for r in windows),mtime=0))
(D/'sources.json').write_bytes(js.dumps(refs,option=js.OPT_INDENT_2))
print('verified',len(x),len(q),len(res),len(vocab))
