"""Independent review of H163 and linked H162 evidence; requires numpy and tokenizers."""
import csv, io, json, zipfile, gzip, hashlib, sys, os
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer
root=Path(__file__).resolve().parents[3]
D=Path(sys.argv[1]) if len(sys.argv)>1 else Path.home()/'Downloads'
out=root/'out/h163_review'
out.mkdir(parents=True,exist_ok=True)
def check(path,h):
    with path.open('rb') as src:assert hashlib.file_digest(src,'sha256').hexdigest()==h
def archive(n,h):
    path=D/f'h{n}_summary.zip'
    check(path,h)
    f=zipfile.ZipFile(path)
    assert f.testzip() is None
    lines=f.read('SHA256.txt').decode().splitlines()
    assert {s[66:] for s in lines}==set(f.namelist())-{'SHA256.txt'}
    for s in lines:assert hashlib.sha256(f.read(s[66:])).hexdigest()==s[:64]
    return f
z=archive(163,'71fe683e58c0192443477ba4bbc50833c0b63f28d62d5a9ad6d7734064a4d3bd')
a=archive(162,json.loads(z.read('run.json'))['h162'])
def read(name,f=z):return list(csv.DictReader(io.StringIO(f.read(name+'.csv').decode('utf-8-sig'))))
def save(name,rows):
    with (out/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as h:
        w=csv.DictWriter(h,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def lines(n):return map(json.loads,gzip.decompress(a.read('input/'+n+'.jsonl.gz')).splitlines())
inv=read('inventory'); assert len(inv)==2243
old={r['job']:r for r in read('jobs',a)}
assert len(old)==len(set(r['job'] for r in inv))==2243
for r in inv:
    o=old[r['job']]
    assert r['attention_sha256']==o['sha256'] and r['status']==o['status'] and r['uid']==o['uid']
    assert float(r['max_norm_error'])<.005 and float(r['max_mass_error'])<.005
feat=read('features')
assert len(feat)==2279 and not z.read('issues.csv')
with np.load(io.BytesIO(z.read('heads.npz')),allow_pickle=False) as h, np.load(io.BytesIO(a.read('heads.npz')),allow_pickle=False) as oldh:
    assert np.allclose(h['raw'],oldh['log_RL_LR'],atol=2e-6)
    assert np.allclose(h['raw']-h['task_baseline'],h['residual'],atol=2e-6)
    means=h['residual'].mean((1,2))
    assert np.allclose(means,[float(r['residual']) for r in feat],atol=2e-6)
seen=set()
for r in read('matches'):
    idx=int(r['index'])
    assert r['control_uid']!=feat[idx]['uid'] and (idx,r['control_uid']) not in seen
    seen.add((idx,r['control_uid']))
assert len(seen)==20*2279
print('Verified',len(inv),'states',len(feat),'pairs',len(seen),'control links')
tkpath=root/'out/h150_offline/tokenizer.json'
check(tkpath,'b2f85729378b484c6e835481e4a21c887aa3e53139070d5efea962c2f9ab2866')
tk=Tokenizer.from_file(str(tkpath))
jobs={r['job']:r for r in lines('jobs')}
cases=read('input/cases',a)
op=read('operands');left=[r for r in op if r['first']=='left']
stable=read('edge_stable_right')
mistakes=[r for r in stable if r['error_before']=='1']
assert len(mistakes)==3 and len(stable)==18
for r in op:
    q=cases[int(r['id'])]
    assert r['uid']==q['uid'] and r['prior']==q['prior'] and r['truth']==q['truth']
    for k in ('visible','operand','operand_end','result','final_text','next4','stable_operand'):r[k]=q[k]
    r['wrong']=int(r['prior']!=r['truth'])
    r['result_in_window']=int(r['result'] in (r['final_text']+r['next4']).replace(',',''))
    r['weak_R']=1-float(r['pR'])
save('digits_context',op)
save('specific_examples',[r for r in op if int(r['id']) in (341,78,71,68,292,342,344,188,5)])
forks=read('edge_right_first_forks')
graded=read('edge_graded')
assert len(forks)==196 and len(graded)==140
blocks={str(i):(x,y) for i,x,y in lines('blocks')}
for r in forks+graded:
    job=jobs[r['job']]
    assert r['first']=='right' and r['R']==r['A'] and int(r['R'])>=24 and int(r['L'])<int(r['R'])
    for k,path in zip('AB',blocks[r['id']]):
        tokens=job['block_ids'].copy()
        for step in path:
            for idx,val in zip(step[3],step[4],strict=True):tokens[idx]=val
        for pos in 'LR':assert tokens[int(r[pos])]==int(r[k+'_'+pos])
        r['block_'+k]=tk.decode(tokens)
    assert (r['A_R']!=r['B_R'])==bool(int(r['R_written_diff']))
    r['different']=int(r['delta'] not in ('','0'))
    r['positive']=int(r['delta']=='1')
save('edge_graded_context',graded)
save('edge_six',[r for r in graded if r['different'] and int(r['R_written_diff'])])
print('All',Counter((r['R_written_diff'],r['L_written_same'],r['delta']) for r in graded))
# Cluster bootstrap AUROC. Each sampled uid brings every fork for both quantizers.
rng=np.random.default_rng(163081)
def scores(rows,label,keys,task):
    y=np.array([int(t[label]) for t in rows])
    ix,idx=np.unique([r['uid'] for r in rows],return_inverse=True)
    pos,neg=idx[y==1],idx[y==0]
    if not len(pos)*len(neg):return []
    weights=rng.multinomial(len(ix),np.full(len(ix),1/len(ix)),size=10000)
    total=weights[:,pos].sum(1)*weights[:,neg].sum(1)
    valid=total>0
    base=None;result=[]
    for field in keys:
        v=np.array([float(t[field]) for t in rows])
        x=v[y==1,None];z=v[y==0][None,:]
        mat=(x>z)+.5*(x==z)
        pair=np.zeros((len(ix),len(ix)))
        np.add.at(pair,(pos[:,None],neg[None,:]),mat)
        auc=(np.einsum('ij,ij->i',weights@pair,weights)[valid]/total[valid])
        if base is None:base=(mat.mean(),auc)
        lo,hi=np.quantile(auc,[.025,.975])
        dlo,dhi=np.quantile(auc-base[1],[.025,.975])
        result.append(dict(task=task,score=field,n=len(y),positive=int(sum(y)),tasks=len(ix),pos_tasks=len(set(pos)),neg_tasks=len(set(neg)),
          auc=mat.mean(),lo=lo,hi=hi,delta_vs_weak_R=mat.mean()-base[0],delta_lo=dlo,delta_hi=dhi,valid_replicates=int(valid.sum())))
    return result
stats=[]
for name,rows,label in [('written_change',forks,'R_written_diff'),('next_change',forks,'Lfirst_Rchanges'),
     ('final_direction',[r for r in graded if r['different']],'positive'),('right_first_wrong',stable,'error_before'),
     ('left_first_initial_wrong',left,'wrong'),('left_first_initial_wrong_no109',[r for r in left if r['uid']!='omni/109'],'wrong')]:
    for mode in ('all','Q','K'):
        s=[r for r in rows if mode in ('all',r['mode'])]
        stats+=scores(s,label,['weak_R','residual','rl_excess','copy_excess','matched'],name+'_'+mode)
save('cluster_auc',stats)
for r in stats:
    if r['task'].endswith('_all') and r['score'] in ('weak_R','residual','rl_excess'):
        print(r['task'],r['score'],*[round(r[k],4) for k in ('auc','lo','hi','delta_lo','delta_hi')])
for key in ('all','Q','K'):
    d=[r for r in graded if key in ('all',r['mode'])]
    print(key,'unequal tasks',len(set(r['uid'] for r in d if r['different'])))
    for k in ('raw','residual','matched'):
        print(k,Counter(int(r['delta']) for r in d if float(r[k])>0))
for group in [left,[r for r in left if r['uid']!='omni/109']]:
    print('Local',len(group),Counter((r['digit_gain'],float(r['rl_excess'])>0) for r in group))
# Identify repeated final-outcome labels and locate the first block with different written IDs.
rr={(r['id'],r['arm']):r for r in read('records_all') if r['family']=='fork'}
seq={h:{b:v for b,v,s in d} for h,k,u,m,d,w in lines('traces')}
rows=[];tests=[]
for label,events in [('all',read('graded')),('edge_native_R',graded)]:
    groups=defaultdict(list)
    for r in events:
        A,B=(rr[r['id'],arm]['trace'] for arm in 'AB')
        off=int(r['offset'])
        assert off in seq[A] and off in seq[B]
        div=next((x for x in sorted(seq[A].keys()|seq[B].keys()) if seq[A].get(x)!=seq[B].get(x)),None)
        assert div is None or div>=off
        r.update(A_trace=A,B_trace=B,first_diff_offset=div,blocks_to_diff=None if div is None else (div-off)//32,
                 when='identical' if div is None else 'here' if div==off else 'later')
        groups[A,B].append(r)
    for key,v in groups.items():
        assert len({(r['delta'],r['uid'],r['mode']) for r in v})==1
        v.sort(key=lambda r:(int(r['offset']),int(r['n']),int(r['id'])))
        for i,r in enumerate(v):r.update(index_in_pair=i+1,in_pair=len(v))
    save('timeline_'+label,events)
    for subset,s in [('events',events),('first_in_pair',[g[0] for g in groups.values()]),
                     ('first_in_different_block',[next(r for r in g if r['when']=='here') for g in groups.values() if any(r['when']=='here' for r in g)])]:
        for mode in ('all','Q','K'):
            for metric in ('delta','residual_gain'):
                t=[r for r in s if mode in ('all',r['mode'])]
                by=defaultdict(list)
                for r in t:by[r['uid']].append(int(r[metric]))
                vals=np.array([np.mean(row) for row in by.values()])
                lo,hi=np.quantile(rng.choice(vals,(10000,len(vals))).mean(1),[.025,.975])
                active=vals[vals!=0]
                if len(active)<=16:
                    signs=((np.arange(1<<len(active))[:,None]>>np.arange(len(active)))&1)*2-1
                    p=np.mean(abs(signs@active)>=abs(active.sum())-1e-10)
                else:
                    n=sum(np.sum(abs((rng.integers(0,2,(1000,len(active)))*2-1)@active)>=abs(active.sum())-1e-10) for _ in range(50))
                    p=(n+1)/50001
                tests.append(dict(sample=label,subset=subset,mode=mode,score=metric,n=len(t),uids=len(by),
                     wins=sum(int(r[metric])>0 for r in t),losses=sum(int(r[metric])<0 for r in t),
                     mean=vals.mean(),lo=lo,hi=hi,p=p))
    print(label,len(events),len(groups),Counter((r['when'],r['delta']) for r in events))
best=0
for i,r in enumerate(sorted(tests,key=lambda r:r['p'])):
    best=max(best,min(1,r['p']*(len(tests)-i)));r['holm']=best
save('pair_tests',tests)
for r in tests:
    if r['mode']=='all' or r['subset']=='first_in_pair':print(*list(r.values())[:8],*[round(x,4) for x in list(r.values())[8:]])
print('OK')
