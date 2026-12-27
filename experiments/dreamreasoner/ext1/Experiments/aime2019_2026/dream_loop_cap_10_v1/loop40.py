import sys,json,gzip,hashlib,csv,os,zipfile
from pathlib import Path
out,att,rank=map(Path,sys.argv[1:4])
jobs=[(2023,0,0),(2041,0,1),(2058,1,0),(2046,1,1),(2058,0,0),(2057,0,1),(2056,0,0),(2062,0,1),(2031,0,0),(2016,0,1)]
def period(x):
    for j in range(1,min(256,len(x)//3)+1):
        n=max(64,3*j)
        if len(x)>=n and x[-n:-j]==x[-n+j:]:
            return j
    return 0
def limit(chosen,scores,cap):
    if not cap or len(chosen)<=cap:return chosen
    return sorted(sorted(chosen,key=lambda j:(-scores[j],j))[:cap])
def plan():
    for i,q,r in jobs:
        m='qumix_k4v4' if q else 'dllm_kvq_k4v4'
        name='bf_rank' if r else 'control'
        path=rank/f'{i}_{m}_{name}.json'
        a=json.loads(path.read_bytes())
        x=a['token_ids']
        assert len(x)==16384 and not a['correct'] and period(x)
        with gzip.open(path.with_suffix('.jsonl.gz')) as f:
            found=None
            for line in f:
                b,t,orig,bf,ch,h,z,pr,bt,bp=json.loads(line)
                if t==1 and b>=64 and period(x[:b]):
                    found=b
                    break
            assert found
            for line in __import__("itertools").chain([line],f):
                b,t,orig,bf,ch,h,z,pr,bt,bp=json.loads(line)
                scores=dict(zip(h,bp if r else pr))
                if len(ch)>8:
                    assert [len(limit(ch,scores,k)) for k in (8,4,1)]==[8,4,1]
                    break
            else:raise ValueError(path)
        print(i,m,name,'trigger',found,'period',period(x[:found]))
        yield i,m,name,path,a,found
jobs2=list(plan())
s=(rank/'rank.py').read_text()
assert hashlib.sha256(s.encode()).hexdigest()=='fcb3326e7a8df6840ee3b650e2987c05a91ab54abd1a8eab9aa5cad0806cad88'
s=s[:s.index('if sys.argv[3]=="check"')]+s[s.index('model=p.AutoModelForCausalLM'):s.index('rows=[]')]
s=s.replace('        chosen=q\n','        chosen=limit(q,prob[0].tolist(),run["cap"] if start-n>=run["trigger"] else 0)\n').replace('q,None,q,hidden','q,None,chosen,hidden')
s=s.replace('        run["boundary_ties"]+=','        if start-n>=run["trigger"]: chosen=limit(chosen,bp[0].tolist(),run["cap"])\n        run["boundary_ties"]+=')
s=s.replace('    for j in chosen:\n','    if len(chosen)<len(q):\n        run["limited"]+=1\n        run["changed"]+=int(run["name"]=="control")\n    for j in chosen:\n')
s=s.replace('if branch["name"]=="control":','if branch["name"]=="control" and not branch["cap"]:')
assert s.count('chosen=limit(')==2 and 'and not branch["cap"]' in s
compile(s,'driver','exec')
if sys.argv[4]=='check':sys.exit()
ns=dict(__file__=str(Path(__file__)),limit=limit)
exec(s,ns)
p=ns['p'];tok=ns['tok']
rows=[]
for i,m,name,path,a,start in jobs2:
    c,item,prompt,src=ns['inputs'](i,m)
    ident=hashlib.sha256(path.read_bytes()+Path(__file__).read_bytes()+ns['key'](src,prompt,c).encode()).hexdigest()
    for cap in (0,8,4,1):
        dest=out/f'{i}_{m}_{name}_cap{cap}.json'
        trace=dest.with_suffix('.jsonl.gz')
        if not dest.exists():
            print('Starting',dest.name)
            run=dict(name=name,start=-1,step=-1,tokens_by_pos={},trigger=start,cap=cap,limited=0,boundary_ties=0,different=0,count_change=0,clean=0,changed=0,distinct=0,bf_calls=0)
            tmp=trace.with_suffix('.part')
            with gzip.open(tmp,'wt',compresslevel=2) as f:
                run['trace']=f
                _,_,r=ns['scope']['replay'](ns['model'],tok,ns['gen'],c,ns['policy']['policy'],ns['qm'],ns['params'],(item,prompt),branch=run)
            x=run['tokens'];y=a['token_ids']
            assert x[:start]==y[:start]
            if cap==0:assert x==y and r['nfe']==a['nfe']
            else:assert run['limited']>0
            with gzip.open(tmp) as f,gzip.open(path.with_suffix('.jsonl.gz')) as old:
                for line in f:
                    b,t,_,_,ch,*_=json.loads(line)
                    if cap and b>=start:assert len(ch)<=cap
                    else:
                        ref=json.loads(next(old))
                        assert [b,t,ch]==[ref[0],ref[1],ref[4]]
                if not cap:assert next(old,None) is None
            text=tok.decode(x,skip_special_tokens=True)
            r.update(id=i,mode=m,arm=name,cap=cap,trigger=start,period=period(y[:start]),end_period=period(x),closed='</think>' in text,hit_limit=len(x)==16384,limited=run['limited'],bf_calls=run['bf_calls'],first_diff=next((k for k,(u,v) in enumerate(zip(x,y)) if u!=v),len(x) if x!=y else -1),source=str(path),trace=str(trace),key=ident,token_ids=x,text=text,gold=c['gold'])
            tmp.replace(trace)
            ns['save'](dest,r)
        r=p.read(dest)
        assert r['key']==ident and trace.stat().st_size>0
        rows.append({k:v for k,v in r.items() if k not in ('token_ids','text')})
        with (out/'results.tmp').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
        (out/'results.tmp').replace(out/'results.csv')
        print('Verified',len(rows),'/40',dest.name,'answer',r['pred'],'correct',r['correct'],'end_period',r['end_period'],'NFE',r['nfe'])
with zipfile.ZipFile(out/'results.part','w',zipfile.ZIP_DEFLATED) as z:
    for pat in ('*.json','*.jsonl.gz','*.py','results.csv'):
        for f in out.glob(pat):z.write(f,f.name)
(out/'results.part').replace(out/'results.zip')
(out/'FINISHED').write_text('40/40\n')
