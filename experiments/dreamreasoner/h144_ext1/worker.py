"""H144. Frozen masked inputs, no sampling or answer generation."""
import os,sys,gzip,json,csv,io,hashlib,shutil,tempfile,zipfile,importlib,time
from pathlib import Path
from contextlib import ExitStack
from types import SimpleNamespace
import numpy as np

def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def bits(x):
    return x.contiguous().view(torch.int16).cpu().numpy().view('<u2')

def disk(root,extra=0):
    if shutil.disk_usage(root).free < (20<<30)+(64<<20)+extra:
        print('Disk reserve reached, resume later',flush=True)
        raise SystemExit(75)

def atomic(path,data):
    if isinstance(data,str): data=data.encode()
    tmp=path.with_suffix(path.suffix+'.part')
    tmp.write_bytes(data)
    tmp.replace(path)

def encode(x):
    return json.dumps(x,sort_keys=True,allow_nan=False,ensure_ascii=False,indent=1)+'\n'

def load(root,run):
    global torch
    spec=json.loads((root/'input/protocol.json').read_bytes())
    base=root.parent/'dream_attention_commit_0db22f27bf38'
    assert sha(base/'probe.py')=='37f4190111f74993956ab26415068e97d5a4fdfddec5fab283dcfdfce3b87984'
    sys.path.insert(0,str(base))
    import torch,probe as p,transformers
    assert (p.MODEL,p.REV)==(spec['model'],spec['revision'])
    assert str(torch.__version__)==spec['torch'] and transformers.__version__==spec['transformers']
    for path,field in [(p.QM/'quant_runner_k4v4.py','qm'),(p.KV/'policy.json','policy'),
                       (p.QM/'calibration_k4v4.pt','cal'),(Path(p.kv.__file__),'kv')]:
        assert sha(path)==spec['h64_protocol'][field],('source mismatch',path)
    if not run:return
    assert os.environ['CUDA_VISIBLE_DEVICES'].startswith('GPU-') and torch.cuda.device_count()==1
    assert 'H200' in torch.cuda.get_device_name(0)
    cfg=dict(revision=p.REV,trust_remote_code=True,local_files_only=True)
    m=p.AutoModelForCausalLM.from_pretrained(p.MODEL,dtype=torch.bfloat16,**cfg).cuda().eval()
    mod=importlib.import_module(type(m).__module__)
    g=importlib.import_module(type(m).__module__.rsplit('.',1)[0]+'.generation_utils')
    assert sha(Path(g.__file__))==spec['h115_gen_sha'] and sha(Path(mod.__file__))==spec['h115_model_code_sha']
    qm,params,ck=p.load_qumix()
    policy=p.read(p.KV/'policy.json')
    assert policy['v_bits']==4 and len(m.model.layers)==len(params)==len(policy['policy'])==36
    assert ck==spec['calibration_sha'] and not getattr(m.config,'use_sliding_window',False)
    assert m.config.hidden_size==4096 and m.config.mask_token_id==spec['mask_id'],('model config',m.config.mask_token_id)
    env=dict(device=torch.cuda.get_device_name(0),gpu=os.environ['CUDA_VISIBLE_DEVICES'],torch=str(torch.__version__),
             cuda=torch.version.cuda,transformers=transformers.__version__,python=sys.version,numpy=np.__version__,
             config=m.config.to_dict(),source_sha=sha(root/'worker.py'),pilot_sha=(root/'package.sha256').read_text().strip())
    # Some transformers configs use torch.dtype, Path or other non-JSON attributes.
    env=json.loads(json.dumps(env,default=str))
    return SimpleNamespace(m=m,g=g,qm=qm,params=params,policy=policy['policy'],kv=p.kv,device='cuda',env=env)

def rebuild(rt,a,mode,att,pos,ids,root):
    m,g=rt.m,rt.g
    n=len(a['prompt_ids'])
    start=a['position_start']
    cache=g.DynamicCache()
    def kw(s,e,past,store):
        return dict(position_ids=pos[:,s:e],attention_mask=att[:,s:e,:e],
                    past_key_values=past,use_cache=True,store_kv=store)
    with ExitStack() as stack:
        obs=None
        if mode=='Q':
            obs=rt.qm.Observer(m,rt.params,n,set())
            for i,l in enumerate(m.model.layers):
                stack.callback(l.self_attn.k_norm.register_forward_hook(obs.capture(i)).remove)
        pre=a['prefill']
        if pre:
            (obs or m.forward)(ids[:,:pre],**kw(0,pre,cache,True))
        for s in range(pre,start+1,32):
            if (s-pre)%512==0:disk(root)
            assert cache.get_seq_length()==s
            eff=cache
            if mode=='K' and s:
                first=ids[:,s:s+32].clone()
                first[:,max(0,n-s):]=a['mask_id']
                eff=rt.kv.quantized_cache(m,m.forward,first,kw(s,s+32,cache,False),rt.policy)
            if s==start:break
            (obs or m.forward)(ids[:,s:s+32],**kw(s,s+32,eff,True))
            if eff is not cache:
                for i,l in enumerate(eff.layers):
                    cache.update(l.keys[:,:,s:],l.values[:,:,s:],i)
                del eff
        raw=obs.exact_cache(cache) if obs else cache
    assert eff.get_seq_length()==raw.get_seq_length()==start
    return eff,raw,kw(start,start+32,eff,False)

def capture(rt,block,kw,a):
    layers=rt.m.model.layers
    outputs={k:{} for k in ('hidden','attention','heads')}
    def save(name,i,x):
        if isinstance(x,(tuple,list)):x=x[0]
        assert i not in outputs[name] and x.shape[:2]==(1,32) and x.dtype==torch.bfloat16,(name,i,x.shape,x.dtype)
        outputs[name][i]=x[0].detach().clone()
    with ExitStack() as stack:
        for i,l in enumerate(layers):
            att=l.self_attn
            proj=getattr(att,'o_proj',None)
            if proj is None:proj=att.out_proj
            stack.callback(l.register_forward_hook(lambda m,x,y,i=i:save('hidden',i,y)).remove)
            stack.callback(att.register_forward_hook(lambda m,x,y,i=i:save('attention',i,y)).remove)
            stack.callback(proj.register_forward_pre_hook(lambda m,x,i=i:save('heads',i,x)).remove)
        logits=rt.m.forward(block,**kw).logits
    t,p=rt.g.sample_with_temperature_topk_topp(logits,temperature=0.,top_k=0,top_p=1.)
    h=a['hidden']
    tokens=t[0,h].tolist()
    probs=p[0,h].tolist()
    assert all(np.isfinite(probs))
    pred=dict(tokens=tokens,probs=probs,winner=h[probs.index(max(probs))],ties=probs.count(max(probs)))
    arr={}
    for name,v in outputs.items():
        x=torch.stack([v[j] for j in range(len(layers))])
        assert torch.isfinite(x).all()
        arr[name]=bits(x)
    return pred,arr

def cache_stats(eff,raw,bf,mode,arr):
    dig=hashlib.sha256()
    for field in ('keys','values'):
        stats=[];recent=[]
        for i,l in enumerate(eff.layers):
            x=getattr(l,field)[0]
            y=getattr(raw.layers[i],field)[0]
            z=getattr(bf.layers[i],field)[0]
            assert x.shape==y.shape==z.shape and x.dtype==y.dtype==z.dtype==torch.bfloat16
            dig.update(bits(x).tobytes())
            if mode=='B':continue
            dig.update(bits(y).tobytes())
            x,y,z=x.float(),y.float(),z.float()
            # Sum over head channels, never over prefix positions or heads.
            stats.append(torch.stack([v.square().sum(-1) for v in (x-z,x-y,y-z,z,y)],-1))
            recent.append(torch.stack([(x-z)[:,-32:],(x-y)[:,-32:]],0))
        if stats:
            arr[field+'_sq']=torch.stack(stats).cpu().numpy()
            arr[field+'_recent']=torch.stack(recent).cpu().numpy()
            assert np.isfinite(arr[field+'_sq']).all()
    return dig.hexdigest()

def run_one(rt,a,root):
    ids=torch.tensor([a['prompt_ids']+a['prefix_ids']+a['block_ids']],device=rt.device)
    s=a['position_start']
    assert ids.size(1)==s+32 and s%32==0 and s>0
    count=(len(a['prompt_ids'])+24576+31)//32
    pos=torch.arange(count*32,device=rt.device)[None]
    att=rt.g.build_block_diffusion_attention_mask(count,32,rt.device,batch_size=1)
    out={};preds={};bf=None
    for mode in 'BQK':
        eff,raw,kw=rebuild(rt,a,mode,att,pos,ids,root)
        if mode=='B':bf=eff
        pred,arr=capture(rt,ids[:,s:],kw,a)
        assert eff.get_seq_length()==s
        pred['cache_digest']=cache_stats(eff,raw,bf,mode,arr)
        preds[mode]=pred
        out.update({mode+'_'+k:v for k,v in arr.items()})
        del eff,raw,kw,arr
    return preds,out

def compare(p,t,q,w):
    return dict(token_diffs=sum(i!=j for i,j in zip(p['tokens'],t,strict=True)),
                prob_diffs=sum(i!=j for i,j in zip(p['probs'],q,strict=True)),
                max_abs_prob=max(abs(i-j) for i,j in zip(p['probs'],q,strict=True)),
                winner_exact=p['winner']==w and p['ties']==1)

def check_refs(rows,anchors,preds,arr):
    result=[]
    for a in rows:
        mode=a['mode'];ref=a['anchor'];pid=a['pilot_id']
        rec=dict(pilot_id=pid,mode=mode,source=a['source'],kind=a['kind'])
        for key,prefix in [('B','bf'),(mode,'q')]:
            c=compare(preds[key],a[prefix+'_tokens'],a[prefix+'_probs'],a[prefix+'pos'])
            rec.update({prefix+'_'+k:v for k,v in c.items()})
        x=arr[mode+'_hidden'][ref['layers']][:,ref['positions']]
        y=anchors[pid]
        assert x.shape==y.shape
        def fp(u):return (u.astype('<u4')<<16).view('<f4')
        rec.update(hidden_elements=x.size,hidden_diffs=int((x!=y).sum()),hidden_max_abs=float(np.max(abs(fp(x)-fp(y)))))
        rec['exact']=not rec['hidden_diffs'] and all(rec[k+'_winner_exact'] and not rec[k+'_token_diffs'] and not rec[k+'_prob_diffs'] for k in ('q','bf'))
        result.append(rec)
    return result

def classify(h,b,p):
    if b['ties']!=1 or p['ties']!=1:return 'tie'
    i,j=h.index(p['winner']),h.index(b['winner'])
    return ('clean','token_only','Pure','Mixed')[2*(i!=j)+int(any(p['tokens'][v]!=b['tokens'][v] for v in (i,j)))]

def replay(rt,rows,anchors,root):
    a=rows[0]
    with torch.inference_mode():
        pred,arr=run_one(rt,a,root)
        refs=check_refs(rows,anchors,pred,arr)
        p2,x2=run_one(rt,a,root)
    diff={k:int(np.count_nonzero(v.view('u1')!=x2[k].view('u1'))) for k,v in arr.items()}
    for mode in 'BQK':
        p=pred[mode]
        p['repeat_exact']=p==p2[mode] and not any(v for k,v in diff.items() if k.startswith(mode+'_'))
        p['kind']=classify(a['hidden'],pred['B'],p) if mode!='B' else 'reference'
    ok=all(p['repeat_exact'] for p in pred.values()) and all(r['exact'] for r in refs)
    doc=dict(input_sha=a['input_sha'],uid=a['uid'],position_start=a['position_start'],hidden=a['hidden'],
             predictions=pred,refs=refs,repeat=p2,different_bytes=diff,status='PASS' if ok else 'REVIEW',
             env=rt.env)
    return doc,arr,{} if all(p['repeat_exact'] for p in pred.values()) else x2

def groups(root):
    data={}
    with gzip.open(root/'input/replay64.jsonl.gz','rb') as f:
        for line in f:
            a=json.loads(line)
            data.setdefault(a['input_sha'],[]).append(a)
    with (root/'input/matched_inputs.csv').open(encoding='utf-8-sig') as f:
        plan=list(csv.DictReader(f))
    assert len(plan)==len(data)==59 and len(set(d['input_sha'] for d in plan))==59
    for d in plan:
        rows=data[d['input_sha']]
        assert {a['mode']:a['pilot_id'] for a in rows}=={m:d[m] for m in 'QK' if d[m]}
    return data

def save_job(root,doc,arr,repeat):
    h=doc['input_sha']
    disk(root,sum(v.nbytes for v in [*arr.values(),*repeat.values()]))
    with tempfile.TemporaryDirectory(dir=root,prefix='pending_') as tmp:
        dst=Path(tmp)/'data'
        dst.mkdir()
        (dst/'state.json').write_text(encode(doc),encoding='utf8')
        np.savez(dst/'tensors.npz',**arr)
        if repeat:np.savez(dst/'repeat.npz',**repeat)
        manifest={p.name:sha(p) for p in dst.iterdir()}
        (dst/'done.json').write_text(encode(manifest))
        disk(root)
        dst.rename(root/'results'/h)

def existing(root,data):
    docs=[]
    for h,rows in data.items():
        d=root/'results'/h
        if not d.exists():continue
        manifest=json.loads((d/'done.json').read_bytes())
        assert {'state.json','tensors.npz'}<=set(manifest)<=set(['state.json','tensors.npz','repeat.npz'])
        for name,checksum in manifest.items():
            assert sha(d/name)==checksum,('damaged job',h,name)
        doc=json.loads((d/'state.json').read_bytes())
        assert doc['input_sha']==h and [r['pilot_id'] for r in doc['refs']]==[a['pilot_id'] for a in rows]
        assert doc['env']['pilot_sha']==(root/'package.sha256').read_text().strip()
        docs.append(doc)
    return docs

def table(root,name,rows):
    s=io.StringIO()
    w=csv.DictWriter(s,fieldnames=list(rows[0]),lineterminator='\n')
    w.writeheader();w.writerows(rows)
    atomic(root/name,s.getvalue())

def summary(root,docs,num):
    refs=[];modes=[]
    ngood=sum(d['status']=='PASS' for d in docs)
    for d in docs:
        row={k:d[k] for k in ('input_sha','uid','position_start','status')}
        refs.extend(dict(**row,**r) for r in d['refs'])
        for m,p in d['predictions'].items():
            ref=[r for r in d['refs'] if r['mode']==m or m=='B']
            modes.append(dict(**row,mode=m,reference_ids=' '.join(r['pilot_id'] for r in ref),
                              **{k:p[k] for k in ('kind','winner','ties','repeat_exact')}))
    if refs:
        table(root,'anchors_check.csv',refs)
        table(root,'modes.csv',modes)
    msg=(f'H144 contexts {len(docs)}/{num} remaining {num-len(docs)} PASS {ngood} REVIEW {len(docs)-ngood}\n'
         f'Historical anchors exact {sum(r["exact"] for r in refs)}/{len(refs)} of 64\n'
         f'Independent repeats exact {sum(m["repeat_exact"] for m in modes)}/{len(modes)} of 177\n')
    atomic(root/'summary.txt',msg)
    print(time.strftime('%FT%T%z'),msg.strip(),flush=True)

def finish(root,docs):
    metrics=[]
    for d in docs:
        h=d['input_sha']
        with np.load(root/'results'/h/'tensors.npz',allow_pickle=False) as z:
            for m in 'QK':
                for f in ('keys','values'):
                    x=z[m+'_'+f+'_sq'].sum(axis=2,dtype=np.float64)
                    for i,layer in enumerate(x):
                        for head,(t,l,p,b,r) in enumerate(layer):
                            metrics.append(dict(input_sha=h,status=d['status'],mode=m,field=f,layer=i,head=head,
                                total_sq=t,local_sq=l,propagated_sq=p,bf_sq=b,raw_sq=r,
                                total_relative=(t/b)**.5 if b else '',local_relative=(l/r)**.5 if r else ''))
    table(root,'kv_by_head.csv',metrics)
    files=[root/n for n in ('worker.py','queue.sh','__main__.py','package.sha256','FORMAT.md',
            'summary.txt','anchors_check.csv','modes.csv','kv_by_head.csv')]
    files+=sorted((root/'input').iterdir())
    for d in docs:files+=sorted((root/'results'/d['input_sha']).iterdir())
    disk(root,sum(p.stat().st_size for p in files))
    for name in ('h144_summary','h144_full'):
        dest=root/(name+'.zip')
        tmp=root/(name+'.zip.part')
        with zipfile.ZipFile(tmp,'w',allowZip64=True) as z:
            for p in files:
                if name.endswith('summary') and p.suffix=='.npz' and p.parent.parent==root/'results':continue
                disk(root,p.stat().st_size)
                z.write(p,p.relative_to(root).as_posix(),compress_type=zipfile.ZIP_STORED if p.suffix in ('.npz','.gz') else zipfile.ZIP_DEFLATED)
        with zipfile.ZipFile(tmp) as z:assert z.testzip() is None
        digest=sha(tmp)
        tmp.replace(dest)
        atomic(root/(dest.name+'.sha256'),digest+'  '+dest.name+'\n')
        print('ZIP OK',dest,digest)
    atomic(root/'FINISHED',(root/'summary.txt').read_text())

def main(root,cmd):
    assert __debug__ and sys.platform=='linux'
    data=groups(root)
    (root/'results').mkdir(exist_ok=True)
    disk(root)
    docs=existing(root,data)
    complete={d['input_sha'] for d in docs}
    summary(root,docs,len(data))
    if cmd=='finish':
        assert len(docs)==len(data)
        finish(root,docs)
        return
    if len(docs)==len(data):
        atomic(root/'COLLECTED','59\n')
        return
    assert not (root/'COLLECTED').exists()
    rt=load(root,cmd=='run')
    if cmd=='prepare':
        print('CPU source checks passed')
        return
    assert cmd=='run'
    with np.load(root/'input/anchors_bf16.npz',allow_pickle=False) as anchors:
        for h,rows in data.items():
            if h in complete:continue
            print('Starting',h,rows[0]['uid'],rows[0]['position_start'])
            doc,arr,repeat=replay(rt,rows,anchors,root)
            save_job(root,doc,arr,repeat)
            docs.append(doc)
            print('Committed',h,doc['status'])
            summary(root,docs,len(data))
            del arr,repeat
    atomic(root/'COLLECTED','59\n')

if __name__=='__main__':main(Path(sys.argv[1]),sys.argv[2])
