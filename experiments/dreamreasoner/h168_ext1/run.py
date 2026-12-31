import sys,json,time,gzip,zipfile,tempfile,os,csv,hashlib,io,re,shutil
from pathlib import Path
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root))
from worker import load,disk,atomic,sha,encode
from verify import validate
dest=root/'results'
prior='4dd58b0be2d385f0960405461cdf19e3fb3bf269093a99411f5fb5b2c117fb73'
def import_probes():
    old=root.parent/'dream_h168_mechanism_v1'
    if not (old/'package.sha256').exists():return
    assert (old/'package.sha256').read_text().strip()==prior
    for name in ['worker.py','probe168.py','verify.py','input/jobs.json.gz','input/protocol.json']:
        assert sha(old/name)==sha(root/name),name
    for a in jobs:
        key=a['id']+'_probe'
        src=old/'results'/key
        if (dest/key).exists() or not (src/'DONE').is_file():continue
        disk(root)
        tmp=Path(tempfile.mkdtemp(dir=dest,prefix='.import_'))
        for name in ['meta.json','probe.json.gz','DONE']:shutil.copyfile(src/name,tmp/name)
        tmp.rename(dest/key)
        assert check(key)['arm']=='probe'
        print('Reused verified probe',key)
def compact(x):return json.dumps(x,separators=(',',':'),allow_nan=False).encode()
def check(k):
    d=dest/k
    if not d.exists():return None
    h=json.loads((d/'DONE').read_bytes())
    for name,v in h.items():assert sha(d/name)==v,(k,name)
    meta=json.loads((d/'meta.json').read_bytes())
    assert meta['id']==k and (meta['package']==package or (k.endswith('_probe') and meta['package']==prior))
    return meta
def commit(d,k,meta):
    disk(root)
    atomic(d/'meta.json',encode(dict(meta,id=k,package=package)))
    atomic(d/'DONE',encode({p.name:sha(p) for p in d.iterdir()}))
    d.rename(dest/k)
    done[k]=check(k)
    progress()
def progress():
    probes=[r for r in done.values() if r['arm']=='probe']
    text='H168 probes %d/88 | same digit %d | exact tokens %d | exact probabilities %d | branches %d/352 | reused %d\n'%(
        len(probes),sum(r['digit'] for r in probes),sum(r['exact'] for r in probes),sum(r['exact_probs'] for r in probes),
        len(done)-len(probes),sum('alias' in r for r in done.values()))
    atomic(root/'summary.txt',text)
    print(time.strftime('%FT%TZ',time.gmtime()),text.strip())
    buf=io.StringIO()
    w=csv.DictWriter(buf,sorted(set().union(*(r.keys() for r in done.values()))|{'id'}))
    w.writeheader()
    w.writerows(done.values())
    atomic(root/'per_id.csv',buf.getvalue())
def branch_key(a,arm):
    first=a['original'][3]
    delay=arm in 'BD'
    forced=None if arm=='B' else a['target_digit']+15 if arm=='C' else a['ids'][a['index']]
    return hashlib.sha256(compact([a['mode'],a['prompt_ids'],a['prefix_ids'],a['block_ids'],a['index'],
                       sorted(first),[a['ids'][k] for k in sorted(first)],a['operands'],delay,forced])).hexdigest()
def run():
    import torch
    from probe168 import measure
    from branch import rollout
    from transformers import AutoTokenizer
    with torch.inference_mode():
        rt=load(root,True)
        atomic(root/f'environment_{time.time_ns()}.json',encode(rt.env))
        spec=json.loads((root/'input/protocol.json').read_bytes())
        tok=AutoTokenizer.from_pretrained(spec['model'],revision=spec['revision'],local_files_only=True,trust_remote_code=True)
        assert tok.encode('0123456789',add_special_tokens=False)==list(range(15,25))
        for key in ['09E','06E']:
            a=next(j for j in jobs if j['id']==key)
            path=root/('smoke_'+key+'.json.gz')
            if path.exists():continue
            trace=[]
            result=rollout(rt,a,'B',root,trace.append,smoke=True)
            assert len(set(r['block'] for r in trace))==2 and a['mask_id'] not in result['change']['operand_ids']
            atomic(path,gzip.compress(compact([trace,result])))
            print('Two-block test passed',key,a['mode'],result['nfe'])
        signatures={}
        for arm in ['probe','rollouts']:
            for a in jobs:
                for v in (['probe'] if arm=='probe' else 'ABCD'):
                    k=a['id']+'_'+v
                    if k in done:
                        if v!='probe':signatures[branch_key(a,v)]=k
                        continue
                    disk(root)
                    start=time.monotonic()
                    d=Path(tempfile.mkdtemp(dir=dest,prefix='.partial_'+k+'_'))
                    meta=dict(arm=v,mode=a['mode'],uid=a['uid'],role=a['role'],case=a['case'],source=a['source'])
                    print('Start',k,a['uid'],a['mode'],d.name)
                    if v=='probe':
                        result=measure(rt,a,root)
                        q=result['quant']
                        meta.update(digit=result['replayed_digit'],exact=q['exact_tokens'],exact_probs=q['exact_probs'],
                                  margin=q['margin'],bf_margin=result['bf']['margin'],initial=q['top'],
                                  end=result['timeline']['quant'][-1]['top'])
                        atomic(d/'probe.json.gz',gzip.compress(compact(result),compresslevel=1))
                        del result
                    else:
                        sig=branch_key(a,v)
                        alias=signatures.get(sig)
                        if v=='D' and done[a['id']+'_B']['written']==a['written_digit']+15:
                            alias=a['id']+'_B'
                        if alias:
                            for name in ['result.json','trace.jsonl.gz']:os.link(dest/alias/name,d/name)
                            res=json.loads((d/'result.json').read_bytes())
                            meta['alias']=alias
                        else:
                            with gzip.open(d/'trace.jsonl.gz','wb',compresslevel=1) as f:
                                res=rollout(rt,a,v,root,lambda r:f.write(compact(r)+b'\n'))
                            res['text']=tok.decode(res['token_ids'],skip_special_tokens=False)
                            atomic(d/'result.json',compact(res))
                        signatures[sig]=k
                        tail=res['text'].rpartition('\\boxed')
                        boxed=re.match(r'\s*\{\s*(\d{1,3})\s*\}',tail[-1]) if tail[1] else None
                        guess=int(boxed[1]) if boxed else None
                        meta.update(length=res['length'],eos=res['eos'],written=res['change']['written'],
                            proposed=res['change']['proposed'],nfe=res['nfe'],replayed_digit=done[a['id']+'_probe']['digit'],
                            aime_preliminary=int(guess==a['gold']) if a['bench']=='aime' and guess is not None and res['eos'] else None)
                    meta['seconds']=round(time.monotonic()-start,3)
                    commit(d,k,meta)
        assert len(done)==440
        atomic(root/'COLLECTED','440\n')
def finish():
    assert len(done)==440
    paths=[p for p in root.iterdir() if p.suffix in ('.py','.sh','.csv','.txt','.json','.sha256') and not p.name.startswith('h168_summary')]
    paths+=list((root/'input').iterdir())
    paths+=list(root.glob('smoke_*.json.gz'))
    for k in done:paths.extend((dest/k).iterdir())
    z=root/'h168_summary.zip'
    disk(root,sum(p.stat().st_size for p in paths)+10**7)
    tmp=z.with_suffix('.zip.part')
    with zipfile.ZipFile(tmp,'w') as f:
        for i,p in enumerate(paths):
            if i%20==0:disk(root)
            f.write(p,p.relative_to(root),zipfile.ZIP_STORED if p.suffix=='.gz' else zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(tmp) as f:assert f.testzip() is None
    tmp.replace(z)
    stamp=sha(z)+'  '+z.name+'\n'
    atomic(root/(z.name+'.sha256'),stamp)
    atomic(root/'FINISHED',stamp)
    print('ZIP OK',stamp)

if __name__=='__main__':
    assert root==Path(sys.argv[1]).resolve() and __debug__
    disk(root)
    package=(root/'package.sha256').read_text().strip()
    jobs=validate(root,True)
    dest.mkdir(exist_ok=True)
    if sys.argv[2]=='prepare':import_probes()
    done={}
    for a in jobs:
        for arm in ('probe','A','B','C','D'):
            k=a['id']+'_'+arm
            r=check(k)
            if r:done[k]=r
    progress()
    if sys.argv[2]=='prepare':load(root,False)
    elif sys.argv[2]=='finish':finish()
    elif sys.argv[2]=='run':run()
    else:raise ValueError(sys.argv)
