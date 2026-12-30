"""Verify H123-A against H94, recompute outcomes and paired task-cluster summaries."""
import csv, gzip, hashlib, io, json, math, sys, zipfile, re
from collections import Counter
from fractions import Fraction
from pathlib import Path
import numpy as np
import pandas as pd
import orjson

def sha(b):
    return hashlib.sha256(b).hexdigest()

def check(z):
    assert len(set(z.namelist()))==len(z.namelist())
    manifest={s[66:]:s[:64] for s in z.read('SHA256.txt').decode().splitlines()}
    assert set(manifest)==set(z.namelist())-{'SHA256.txt'}
    for f,h in manifest.items():
        assert sha(z.read(f))==h,f

def stream(data):
    for line in gzip.decompress(data).splitlines():
        a=orjson.loads(line)
        if isinstance(a,list):
            b,s,q,_,c,h,t,p=a[:8]
            w=None
        else:
            b,s,q,c,h,t,p=[a[k] for k in ('block','step','q','chosen','hidden','tokens','probs')]
            w=a.get('written',a.get('committed_tokens'))
        yield b,s,q,c,h,t,p,w if w is not None else [t[h.index(i)] for i in c]

def verify(trace,job,arm,meta,seq):
    prefix=hashlib.sha256()
    path=[]
    output={}
    fork=job['n']
    x,y=(job['A'],job['B']) if arm in 'AE' else (job['B'],job['A'])
    locked=False
    for n,(b,s,q,c,h,t,p,w) in enumerate(stream(trace),1):
        natural=[t[h.index(i)] for i in c]
        written=natural.copy()
        if n<fork:
            prefix.update(orjson.dumps([b,s,q,c,h,t,p,w]))
            assert c==job['prior'].get(str(n),q)
        elif n==fork:
            assert (b,s,q,c)==(job['block'],job['step'],[job['A']],[x])
            prefix.update(orjson.dumps([b,s,q,h,t,p]))
            initial=t[h.index(y)]
            assert initial==meta['original']
        else:
            assert c==q
        if n>=fork and not locked:
            assert b==job['block']
            path.append([b,s,q,c,h,t,p])
            if y in c:
                i=c.index(y)
                assert n-fork==meta['delay'] and natural[i]==meta['natural'] and y==meta['pos']
                if arm in 'CE':
                    written[i]=initial
                assert (natural[i]!=written[i])==meta['forced'] and meta['written']==written[i]
                locked=True
        assert written==w and len(c)==len(w)
        for k,v in zip(c,w):
            assert b+k not in output
            output[b+k]=v
    assert locked and n==meta['passes'] and all(output[i]==v for i,v in enumerate(seq))
    return prefix.hexdigest(),sha(orjson.dumps(path))

def grade(text,gold,eos,length):
    final=text.split('</think>')[-1]
    if not eos and length==24576 and '\\boxed' not in final:
        return 0,'cap_no_answer'
    assert eos
    box=final.rsplit('\\boxed',1)[-1].lstrip()
    match=re.match(r'\{\s*([+-]?\d+)\s*\}',box)
    if match:
        return int(int(match[1]) in gold),'integer'
    for k,v in [(r'{199-\sqrt{8447}}',199-math.sqrt(8447)),
                (r'{15+\sqrt{8481}}',15+math.sqrt(8481)),(r'{2^{10}=1024}',1024)]:
        if box.startswith(k):
            assert all(abs(v-a)>1e-6 for a in gold)
            return 0,'checked_noninteger_or_expression'
    raise ValueError(final[-150:])

def paired(vals):
    # Equal task weights. Exact sign flips via the distribution of attainable sums.
    scale=math.lcm(*[v.denominator for v in vals])
    effects=[int(v*scale) for v in vals]
    counts=Counter({0:1})
    for x in effects:
        nxt=Counter()
        for v,n in counts.items():
            nxt[v+x]+=n
            nxt[v-x]+=n
        counts=nxt
    p=sum(n for v,n in counts.items() if abs(v)>=abs(sum(effects)))/2**len(effects)
    x=np.array(effects)/scale
    lo,hi=np.percentile(np.random.default_rng(12301).choice(x,(50000,len(vals))).mean(axis=1),[2.5,97.5])
    return dict(delta_pp=100*x.mean(),lo=100*lo,hi=100*hi,p=p)

def main(root,out):
    out.mkdir(exist_ok=True,parents=True)
    rep=pd.read_csv(Path(__file__).resolve().parents[1]/'h123_offline/results/H94_repair.csv').set_index('fid')
    new=root/'h123a.zip'
    old=root/'h94.zip'
    assert sha(new.read_bytes())=='80e8083acc7a88203663ed2e5e5b8120fbeb64fa893657f1642c547797d5b0e7'
    assert sha(old.read_bytes())=='0efb1cb75f896c7e6c00e3d78d5502eef67cd010b2a2dc533e300384b1fc399c'
    z=zipfile.ZipFile(new)
    h94=zipfile.ZipFile(old)
    check(z)
    check(h94)
    assert z.read('plan.json')==h94.read('plan.json')
    jobs=json.loads(z.read('plan.json'))['plan']
    rows=[]
    arms=[]
    for j in jobs:
        fid=j['fid']
        r=rep.loc[fid]
        assert j['uid']==r.uid and j['mode']=={'Q':'qumix_k4v4','K':'dllm_kvq_k4v4'}[r['mode']]
        data=dict(fid=fid,uid=j['uid'],mode=r['mode'],kind=r.kind,ref=r.ref,old_exact=r.all_exact)
        common=set()
        paths={}
        seqs={}
        for arm in 'ABCE':
            folder=f'results/{fid}_{arm}/'
            m=z.read(folder+'meta.json')
            assert sha(m)==z.read(folder+'DONE').decode().strip()
            m=json.loads(m)
            trace=z.read(folder+'trace.jsonl.gz')
            raw=z.read(folder+'result.json')
            assert sha(trace)==m['trace_sha'] and sha(raw)==m['result_sha']
            a=json.loads(raw)
            seqs[arm]=seq=a['token_ids']
            assert a['length']==len(seq)==m['length']<=24576 and a['eos']==m['eos']
            prefix,paths[arm]=verify(trace,j,arm,m,seq)
            common.add(prefix)
            val,reason=grade(a['text'],j['gold'],a['eos'],len(seq))
            before=json.loads(h94.read(folder+'result.json'))
            same=before['token_ids']==seq
            oldtrace=h94.read(folder+'trace.jsonl.gz')
            oldpre=hashlib.sha256()
            first_order_block=None
            before_stream=stream(trace)
            for n,(b,s,q,c,h,t,p,w) in enumerate(stream(oldtrace),1):
                if n<j['n'] and first_order_block is None:
                    fresh=next(before_stream)
                    if fresh[3]!=c:
                        first_order_block=b
                        assert fresh[0]==b and b<j['block']
                        assert seq[:b+32]==before['token_ids'][:b+32]

                oldpre.update(orjson.dumps([b,s,q,c,h,t,p,w] if n<j['n'] else [b,s,q,h,t,p]))
                if n==j['n']:
                    break
            arms.append(dict(**data,arm=arm,source=m['kind'],score=val,reason=reason,eos=a['eos'],
                             length=len(seq),prefix=prefix,old_prefix_equal=prefix==oldpre.hexdigest(),
                             same_tokens_H94=same,first_changed_prior_block=first_order_block,forced=m['forced'],delay=m['delay']))
            data[arm]=val
            data['eos_'+arm]=int(a['eos'])
            data['forced_'+arm]=int(m['forced'])
        assert len(common)==1 and paths['A']==paths['E'] and paths['B']==paths['C']
        for left,right in ['AB','CB','AE','EC']:
            cut=j['block']+32
            data['same_block_'+left+right]=seqs[left][:cut]==seqs[right][:cut]
            data['same_output_'+left+right]=seqs[left]==seqs[right]
            for k in ['','eos_']:
                data[k+right+'-'+left]=data[k+right]-data[k+left]
        data['interaction']=data['B-A']-data['C-E']
        rows.append(data)
        if len(rows)%10==0:
            print('Checked quartets',len(rows))
    ar=pd.DataFrame(arms)
    d=pd.DataFrame(rows)
    assert len(ar)==148 and len(d)==37 and d.uid.nunique()==26
    ar.to_csv(out/'arms.csv',index=False)
    d.to_csv(out/'forks.csv',index=False)
    print(ar[['old_prefix_equal','same_tokens_H94']].value_counts())
    print(ar.reason.value_counts())
    summary=[]
    for label,group in [('all',d),('BF_B',d[d.ref=='B']),('Pure_B',d[(d.ref=='B')&(d.kind=='Pure')]),
                        ('Mixed_B',d[(d.ref=='B')&(d.kind=='Mixed')]),('old_exact',d[d.old_exact]),
                        ('repaired',d[~d.old_exact]),('all_eos',d[d[['eos_'+a for a in 'ABCE']].all(axis=1)])]:
        for mode,sub in [('both',group),*group.groupby('mode')]:
            for k in ('B-A','B-C','E-A','C-E','interaction','eos_B-A','eos_B-C','eos_E-A','eos_C-E'):
                v=sub[k]
                vals=[Fraction(int(x.sum()),len(x)) for _,x in sub.groupby('uid')[k]]
                summary.append(dict(group=label,mode=mode,metric=k,n=len(sub),tasks=len(vals),
                                    **{a:int(sub[a].sum()) for a in 'ABCE'},
                                    wins=int((v>0).sum()),losses=int((v<0).sum()),net=int(v.sum()),**paired(vals)))
    stats=pd.DataFrame(summary)
    family=stats[(stats['mode']=='both')&stats['group'].isin(['all','BF_B','Pure_B'])&
                 stats.metric.isin(['B-A','B-C','E-A','C-E','interaction'])].sort_values('p')
    stats.loc[family.index,'holm15']=np.minimum(1,np.maximum.accumulate(family.p.to_numpy()*np.arange(15,0,-1)))
    prior=family[family.metric.isin(['B-C','E-A','interaction'])]
    stats.loc[prior.index,'holm9']=np.minimum(1,np.maximum.accumulate(prior.p.to_numpy()*np.arange(9,0,-1)))
    stats.to_csv(out/'stats.csv',index=False)
    assert (ar.old_prefix_equal==ar.first_changed_prior_block.isna()).all()
    assert ar.same_tokens_H94.all()
    assert (d.set_index('fid').old_exact.sort_index()==ar.groupby('fid').old_prefix_equal.all().sort_index()).all()
    print(stats.loc[family.index].round(4).to_string(index=False))
    print('Verified',len(ar),'arms,',len(d),'matched quartets')

if __name__=='__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]))
