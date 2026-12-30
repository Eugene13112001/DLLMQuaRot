"""H131-Pilot. One native H64 replay per key, non-storing counterfactual forward at each fork."""
import hashlib,os,sys,gzip,json,zipfile,tempfile,shutil,io,csv,math,copy,importlib,time
from pathlib import Path
from types import SimpleNamespace
from collections import defaultdict,Counter
O=Path(sys.argv[1]).resolve();B=O.parent;R=O/'results';S=O/'source'
P=B/'dream_attention_commit_0db22f27bf38';H=B/'dream_h35_bf_audit_24576_v1'/'h35.zip'
def sha(b):return hashlib.sha256(b).hexdigest()
def digest(f):
    with open(f,'rb') as g:return hashlib.file_digest(g,'sha256').hexdigest()
def enc(x):return json.dumps(x,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode()
def read(f):return json.loads(f.read_bytes())
def guard(size=0):
    if shutil.disk_usage(O).free<20*2**30+size:
        print('STOP: disk reserve 20 GiB',flush=True);raise SystemExit(75)
def put(f,b):
    guard(len(b))
    with tempfile.NamedTemporaryFile(dir=f.parent,delete=False) as g:
        g.write(b);g.flush();os.fsync(g.fileno())
    os.replace(g.name,f)
def freeze(f,b):
    if f.exists():assert digest(f)==sha(b),('frozen input mismatch',str(f))
    else:put(f,b)
def trace(k):return S/(k+'.jsonl.gz')
def unpack(b):return list(map(json.loads,gzip.decompress(b).splitlines()))
def table(rows):
    s=io.StringIO();w=csv.DictWriter(s,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
    return s.getvalue().encode()
def source_files():
    return [O/n for n in ('plan.json','prompts.json','engine64.py','worker.py','queue.sh','protocol.json')]
def init():
    global jobs,groups,protocol,signature,done,prompts
    R.mkdir(exist_ok=True);S.mkdir(exist_ok=True)
    jobs=read(O/'plan.json');protocol=read(O/'protocol.json');prompts=read(O/'prompts.json')
    assert digest(O/'engine64.py')==protocol['engine'] and protocol['cap']==24576
    signature=sha(enc({f.name:digest(f) for f in source_files()}))
    freeze(O/'run.json',enc(dict(signature=signature,format='H131-pilot-v1',hidden='uint16 BF16 [before,after_A,after_B] x [8,17,26,35] x 32 x 4096',traces='shared full A source, fork at n (1-based), one next-state per side; no final answer for B')))
    assert len(jobs)==256 and len({j['id'] for j in jobs})==256 and len({(j['key'],j['block']) for j in jobs})==256
    assert Counter((j['mode'],j['kind']) for j in jobs)=={(m,k):64 for m in 'QK' for k in ('Pure','Mixed')}
    groups=defaultdict(list);done={}
    for j in jobs:
        assert j['uid'].startswith('train/') and j['key']==j['uid'].split('/')[-1]+'_'+('qumix_k4v4' if j['mode']=='Q' else 'dllm_kvq_k4v4')
        groups[j['key']].append(j)
    assert len(groups)==44 and len(prompts)==22
def rowsig(u):
    return [u[k] for k in ('block','step','q','chosen','hidden','tokens','probs')]
def validate(k,raw):
    js=groups[k];assert sha(raw)==js[0]['trace_sha']
    wanted={j['n']:j for j in js};ref=unpack(raw);ph=hashlib.sha256()
    for n,u in enumerate(ref,1):
        b,s,q,c,h,t,p=rowsig(u)
        assert q==c and u['n']==n
        if n in wanted:
            j=wanted[n];a=j['A'];v=j['B']
            assert (b,s,c)==(j['block'],j['step'],[a]) and u['gate']
            assert sorted(h,key=lambda i:(-p[h.index(i)],i!=a,i))[:2]==[a,v]
            assert t[h.index(v)]==j['tokB'] and t[h.index(a)]==j['tokA']
            assert all(t[h.index(i)]==u['bf_tokens'][h.index(i)] for i in [a,v])==(j['kind']=='Pure')
            assert ph.hexdigest()==j['prefix']
            assert sha(enc(['H200',j['uid'],j['mode'],j['prefix'],b,s,h,t,p,q]))==j['exact']
            assert ref[n]['block']==b and ref[n]['step']==s+1 and v in ref[n]['hidden']
        ph.update(enc([b,s,q,c,h,t,p,[t[h.index(i)] for i in c]]))
        if n==max(wanted):break
    assert n==max(wanted)
def inputs():
    files=[Path('H115_training_raw.zip'),B/'dream_h115_full_bf_replay_v1'/'h115_full.zip',Path('h115_full.zip'),O/'H131_Offline.zip',Path('H131_Offline.zip')]
    zz=[zipfile.ZipFile(f) for f in files if f.is_file() and zipfile.is_zipfile(f)]
    try:
        for k,js in groups.items():
            f=trace(k);expected=js[0]['trace_sha']
            if not f.exists():
                for z in zz:
                    for m in ['training/raw/'+f.name,'training_inputs/'+f.name]:
                        if m in z.NameToInfo:
                            raw=z.read(m)
                            if sha(raw)==expected:freeze(f,raw);break
                    if f.exists():break
                if not f.exists():
                    h=B/'dream_h64_pilot100_4x32_24576_v1'/k/'trace.jsonl.gz'
                    if h.is_file() and digest(h)==expected:freeze(f,h.read_bytes())
                if not f.exists():raise FileNotFoundError('Copy H131_Offline.zip to project root and rerun. Missing '+k)
            validate(k,f.read_bytes())
    finally:
        for z in zz:z.close()
    print('Verified 44 H64 traces | 22 train tasks | 256 pre-fork states | all A reused',flush=True)
def load_engine():
    global p,torch,scope
    assert digest(H)==protocol['h35']
    with zipfile.ZipFile(H) as z:
        assert (P/'probe.py').read_bytes()==z.read('source/probe.py')
        freeze(O/'generation_utils.py.txt',z.read('source/generation_utils.py'))
    sys.path.insert(0,str(P))
    import probe as p, torch
    assert str(torch.__version__)==protocol['torch'] and str(p.MODEL)==protocol['model'] and str(p.REV)==protocol['revision']
    for path,field in [(p.QM/'quant_runner_k4v4.py','qm'),(p.KV/'policy.json','policy'),(p.QM/'calibration_k4v4.pt','cal'),(Path(p.kv.__file__),'kv')]:
        assert digest(path)==protocol[field],('version mismatch',path)
    scope=dict(vars(p),p=p,math=math,json=json,SimpleNamespace=SimpleNamespace,copy=copy,collect=collect)
    exec(compile((O/'engine64.py').read_bytes(),'engine64.py','exec'),scope)
    scope['record']=record
def result(j):
    d=R/j['id']
    if not d.exists():return
    m=read(d/'DONE')
    assert m['sig']==signature and m['job']==j and set(m['sha'])=={'trace.jsonl.gz','hidden.bf16','result.json'}
    for f,h in m['sha'].items():assert digest(d/f)==h,(d,f)
    assert (d/'hidden.bf16').stat().st_size==3*4*32*4096*2
    v=read(d/'result.json');assert v['id']==j['id'] and v['exact']==j['exact']
    a,b,c=unpack((d/'trace.jsonl.gz').read_bytes())
    assert a['q']==[j['A']] and b['opened']==j['A'] and c['opened']==j['B']
    for side in [b,c]:
        assert sorted(side['hidden'])==sorted(set(a['hidden'])-{side['opened']})
    assert metrics(j,a,b,c)==v
    return v
def report():
    lines=['H131-Pilot | local A/B | 22 train tasks | 44 shared H64 source traces',f'Verified {len(done)}/256 | remaining {256-len(done)} | reserve 20 GiB']
    for m in 'QK':
        for k in ['Pure','Mixed']:
            u=[r for r in done.values() if r['mode']==m and r['kind']==k]
            lines.append(f'{m} {k} {len(u)}/64 | known sign {sum(r["bound"]!=0 for r in u)}')
    if done:put(O/'per_id.csv',table([done[j['id']] for j in jobs if j['id'] in done]))
    put(O/'summary.txt',('\n'.join(lines)+'\n').encode());print(time.strftime('%FT%T%z'),lines[1],flush=True)
def restore():
    for j in jobs:
        v=result(j)
        if v:done[j['id']]=v
    report()
def metrics(j,base,a,b):
    def loss(side,delayed):
        i=base['hidden'].index(delayed);h=side['hidden'].index(delayed)
        p0=base['probs'][i];p1=side['probs'][h];flip=side['tokens'][h]!=base['tokens'][i]
        return int(flip),p0-(min(p1,1-p1) if flip else p1),p0-(0 if flip else p1)
    ca,la,ua=loss(b,j['A']);cb,lb,ub=loss(a,j['B'])
    lo=lb-ua;hi=ub-la
    exact=(base['p32_B']-a['delayed_original_p32'])-(base['p32_A']-b['delayed_original_p32'])
    return dict(**j,flip_A=ca,flip_B=cb,loss_lo=lo,loss_hi=hi,bound=int(lo>1e-10)-int(hi< -1e-10),delta_p32=exact,sign_p32=int(exact>1e-10)-int(exact< -1e-10))
def publish(j,base,a,b,buffers):
    guard(5*2**20)
    d=Path(tempfile.mkdtemp(prefix='.partial_',dir=R))
    put(d/'trace.jsonl.gz',gzip.compress(b''.join(enc(x)+b'\n' for x in (base,a,b)),mtime=0))
    put(d/'hidden.bf16',b''.join(buffers))
    put(d/'result.json',enc(metrics(j,base,a,b)))
    put(d/'DONE',enc(dict(job=j,sig=signature,gpu=os.environ.get('CUDA_VISIBLE_DEVICES'),sha={f.name:digest(f) for f in d.iterdir()})))
    final=R/j['id'];assert not final.exists()
    d.rename(final)
    done[j['id']]=result(j);report()
def package():
    assert len(done)==256
    guard(2*2**30)
    files=source_files()+[O/n for n in ('summary.txt','per_id.csv','run.json','generation_utils.py.txt')]+[trace(k) for k in groups]
    for j in jobs:
        assert result(j)==done[j['id']]
        files+=sorted((R/j['id']).iterdir())
    sums={f.relative_to(O).as_posix():digest(f) for f in files}
    target=O/'h131_pilot.zip'
    tmp=O/'h131_pilot.tmp'
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_STORED) as z:
        for f,name in zip(files,sums):
            guard(f.stat().st_size+2**20);z.write(f,name)
        z.writestr('manifest.json',enc(sums))
    with zipfile.ZipFile(tmp) as z:
        assert json.loads(z.read('manifest.json'))==sums and len(z.namelist())==len(sums)+1
        for f,h in sums.items():assert sha(z.read(f))==h
    os.replace(tmp,target)
    line=(digest(target)+'  '+target.name+'\n').encode()
    put(O/'h131_pilot.zip.sha256',line);put(O/'FINISHED',line);print('ZIP verified',line.decode(),flush=True)
class Complete(Exception):pass
layers=[8,17,26,35]
def hook(i):
    def save(module,args,out):
        if ctx.get('capture',False):
            v=out if torch.is_tensor(out) else out[0]
            assert v.shape==(1,32,4096) and v.dtype==torch.bfloat16 and i not in ctx['hidden']
            ctx['hidden'][i]=v[0].detach().clone()
    return save
def forward(native,block,kw,save):
    assert kw['store_kv'] is False
    ctx.update(hidden={},capture=save)
    try:out=native(block,**kw)
    finally:ctx['capture']=False
    if save:
        assert set(ctx['hidden'])==set(layers)
        ctx['vectors']=torch.stack([ctx['hidden'][i] for i in layers]).cpu()
        assert torch.isfinite(ctx['vectors']).all().item()
        ctx['hidden'].clear()
    return out
def collect(native,block,kw):
    n=ctx['line']+1
    save=(n in ctx['wanted'] or 'pending' in ctx)
    res=forward(native,block,kw,save)
    if save:ctx.update(logits=res.logits,native=native,block=block,kw=kw)
    return res
def bytes16(v):return v.contiguous().view(torch.int16).numpy().tobytes()
def oldprob(logits,i,t):return float(logits[0,i].float().softmax(-1)[t].item())
def side(base,opened,logits,hidden,tokens,probs,j):
    d=j['A'] if opened==j['B'] else j['B']
    assert sorted(hidden)==sorted(set(base['hidden'])-{opened})
    return dict(block=j['block'],step=j['step']+1,opened=opened,written=base['tokens'][base['hidden'].index(opened)],
        hidden=hidden,tokens=tokens,probs=probs,delayed=d,delayed_original_p32=oldprob(logits,d,base['tokens'][base['hidden'].index(d)]))
def fork(j,base):
    a=j['A'];b=j['B'];block=ctx['block'].clone();mask=ctx['mask']
    assert block.shape==(1,32) and p.ids_where(block==mask)==base['hidden'] and j['tokB']!=mask
    assert sha(bytes16(ctx['vectors'][:,[a,b]].transpose(0,1)))==j['vec_sha'],('hidden drift',j['id'])
    before=bytes16(ctx['vectors'])
    base.update(p32_A=oldprob(ctx['logits'],a,j['tokA']),p32_B=oldprob(ctx['logits'],b,j['tokB']))
    block[0,b]=j['tokB']
    # As in the original H64 generator, a denoising step never commits KV.
    # Only the cloned token block changes. The next native A step must match the archived trace.
    alt=forward(ctx['native'],block,ctx['kw'],True).logits
    t,pr=ctx['gen'].sample_with_temperature_topk_topp(alt,temperature=0.,top_k=0,top_p=1.)
    h=p.ids_where(block==mask)
    obs=side(base,b,alt,h,t[0,h].tolist(),pr[0,h].tolist(),j)
    ctx['pending']=(j,base,obs,before,bytes16(ctx['vectors']))
def record(take,args,check,start,step,n,run):
    ctx['line']+=1;i=ctx['line']
    if i%50==1:guard(5*2**20)
    h=p.ids_where(args[1]);q=p.ids_where(take)
    t=args[2][0,h].tolist();pr=args[3][0,h].tolist()
    obs=[start-n,step+1,q,q,h,t,pr]
    assert obs==rowsig(ctx['ref'][i-1]),('native H64 replay drift',ctx['key'],i,start-n,step+1)
    if 'pending' in ctx:
        j,base,alt,before,after=ctx.pop('pending')
        assert i==j['n']+1 and step==j['step'] and start-n==j['block']
        factual=side(base,j['A'],ctx['logits'],h,t,pr,j)
        publish(j,base,factual,alt,[before,bytes16(ctx['vectors']),after])
    if i in ctx['wanted']:
        j=ctx['wanted'][i]
        fork(j,dict(ctx['ref'][i-1]))
    for k in ['logits','block','kw','native','vectors']:ctx.pop(k,None)
    if i>=ctx['last']+1:
        assert 'pending' not in ctx
        raise Complete()
    return take
def run():
    global ctx
    assert os.environ['CUDA_VISIBLE_DEVICES'].startswith('GPU-') and torch.cuda.device_count()==1
    cfg=dict(revision=p.REV,trust_remote_code=True,local_files_only=True)
    tok=p.AutoTokenizer.from_pretrained(p.MODEL,**cfg)
    model=p.AutoModelForCausalLM.from_pretrained(p.MODEL,dtype=torch.bfloat16,**cfg).cuda().eval()
    gen=importlib.import_module(type(model).__module__.rsplit('.',1)[0]+'.generation_utils')
    assert Path(gen.__file__).read_bytes()==(O/'generation_utils.py.txt').read_bytes()
    qm,params,ck=p.load_qumix()
    assert ck==protocol['cal'] and not getattr(model.config,'use_sliding_window',False)
    policy=p.read(p.KV/'policy.json')
    assert policy['v_bits']==4 and len(model.model.layers)==36
    ctx={}
    handles=[model.model.layers[i].register_forward_hook(hook(i)) for i in layers]
    try:
        for key,js in groups.items():
            wanted={j['n']:j for j in js if j['id'] not in done}
            if not wanted:continue
            print('Replay',key,len(wanted),'to',max(wanted)+1,flush=True)
            ctx=dict(key=key,wanted=wanted,line=0,last=max(wanted),ref=unpack(trace(key).read_bytes()),mask=model.config.mask_token_id,gen=gen)
            branch=dict(name='control',start=-1,step=-1,changed=0)
            try:
                scope['replay'](model,tok,gen,dict(mode=key.split('_',1)[1],query_offsets=[]),policy['policy'],qm,params,prompts[key.split('_',1)[0]],branch=branch)
            except Complete:pass
            assert all(j['id'] in done for j in js),('incomplete replay',key)
    finally:
        for h in handles:h.remove()
def main(action):
    init();inputs();restore()
    if action=='audit':return
    if len(done)!=256:
        load_engine()
        if action=='prepare':print('CPU validation OK',signature);return
        assert action=='run'
        run()
    package()
if __name__=='__main__':main(sys.argv[2])
