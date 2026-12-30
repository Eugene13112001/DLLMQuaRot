"""H162. Frozen masked inputs, no sampling or answer generation."""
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
    n=a['true_prompt_length']
    start=a['position_start']
    cache=g.DynamicCache()
    def kw(s,e,past,store):
        return dict(position_ids=pos[:,s:e],attention_mask=att[:,s:e,:e],
                    past_key_values=past,use_cache=True,store_kv=store)
    with ExitStack() as stack:
        obs=None
        if mode=='Q':
            obs=rt.qm.Observer(m,rt.params,n,set())
            obs.inspect=lambda *args:None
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
        raw=cache
    assert eff.get_seq_length()==raw.get_seq_length()==start
    return eff,raw,kw(start,start+32,eff,False)


def read(root,name):
    with gzip.open(root/'input'/name,'rb') as f:
        yield from map(json.loads,f)

def jobs(root):
    data={}
    for a in read(root,'jobs.jsonl.gz'):
        s=a['position_start'];pr=a['prompt_ids'];h=a['hidden'];b=a['block_ids']
        assert s>0 and s%32==0 and len(pr)+len(a['prefix_ids'])==s
        assert h==[i for i,v in enumerate(b) if v==a['mask_id']] and len(h)==len(a['tokens'])==len(a['probs'])
        assert a['true_prompt_length']//32*32==a['prefill']<=s
        assert a['job'] not in data and a['mode'] in ['Q','K']
        data[a['job']]=a
    return data

def raw_size(a):return 36*32*32*(a['position_start']+32)*2

def capture(rt,a,root,d):
    s=a['position_start'];h=a['hidden'];mode=a['mode']
    ids=torch.tensor([a['prompt_ids']+a['prefix_ids']+a['block_ids']],device=rt.device)
    count=(a['true_prompt_length']+24576+31)//32
    pos=torch.arange(count*32,device=rt.device)[None]
    att=rt.g.build_block_diffusion_attention_mask(count,32,rt.device,batch_size=1)
    eff,raw,kw=rebuild(rt,a,mode,att,pos,ids,root)
    assert bool(kw['attention_mask'].bool().all())
    vv={};hh={}
    def hook(store,i,x):
        assert x.ndim==3 and x.shape[:2]==(1,32)
        store[i]=x.detach()
    with ExitStack() as stack:
        for i,l in enumerate(rt.m.model.layers):
            z=l.self_attn
            proj=getattr(z,'o_proj',None)
            if proj is None:proj=z.out_proj
            stack.callback(z.v_proj.register_forward_hook(lambda m,x,y,i=i:hook(vv,i,y)).remove)
            stack.callback(proj.register_forward_pre_hook(lambda m,x,i=i:hook(hh,i,x[0])).remove)
        logits,pairs=rt.kv.initial_qk(rt.m,rt.m.forward,ids[:,s:],kw)
    assert len(pairs)==len(vv)==len(hh)==36 and eff.get_seq_length()==s
    t,p=rt.g.sample_with_temperature_topk_topp(logits,temperature=0.,top_k=0,top_p=1.)
    ts=t[0,h].tolist();ps=p[0,h].tolist()
    assert np.isfinite(ps).all()
    dims=(len(pairs),pairs[0][0].shape[1],32,s+32)
    assert dims[1]==32,dims
    features=[];errs=[];masses=[];values=[]
    # Full dense distributions. Compute once per head in float32; preserve BF16 bits.
    with gzip.open(d/'attention.npy.gz','wb',compresslevel=1) as f:
        np.lib.format.write_array_header_1_0(f,dict(descr='<u2',fortran_order=False,shape=dims))
        for i,(q,k) in enumerate(pairs):
            if i%4==0:disk(root,raw_size(a)*(36-i)//36)
            cache=eff.layers[i]
            kk=torch.cat((cache.keys,k),2)
            v=vv.pop(i).reshape(1,32,k.shape[1],k.shape[-1]).transpose(1,2)
            vals=torch.cat((cache.values,v),2)
            assert kk.shape==vals.shape and kk.size(2)==s+32
            w=rt.kv.logits(q,kk).softmax(-1)
            assert tuple(w.shape)==(1,*dims[1:])
            mass=(w.sum(-1)-1).abs().max()
            assert mass.item()<2e-5
            recon=torch.einsum('bhgts,bhsd->bhgtd',w.unflatten(1,(k.shape[1],-1)),vals.float()).flatten(1,2).transpose(1,2).reshape(1,32,-1)
            real=hh.pop(i).float()
            errs.append(float(torch.linalg.vector_norm(recon-real)/torch.linalg.vector_norm(real).clamp_min(1e-12)))
            features.append(w[0,:,:,s:].cpu().numpy())
            n=min(s,a['true_prompt_length'])
            masses.append(torch.stack([w[0,:,:,:n].sum(-1),w[0,:,:,n:s].sum(-1),w[0,:,:,s:].sum(-1)],-1).cpu().numpy())
            values.append(torch.linalg.vector_norm(v[0].float(),dim=-1).repeat_interleave(dims[1]//v.shape[1],dim=0).cpu().numpy())
            f.write(bits(w[0].to(torch.bfloat16)).tobytes())
            del w,kk,vals,recon,real
    np.savez_compressed(d/'block.npz',weights=np.stack(features),value_norm=np.stack(values),mass=np.stack(masses))
    drift=max(abs(x-y) for x,y in zip(ps,a['probs'],strict=True))
    ok=ts==a['tokens'] and drift<=1e-6 and max(errs)<0.03
    return dict(job=a['job'],uid=a['uid'],mode=mode,shape=dims,tokens=ts,probs=ps,hidden=h,
                position_start=s,token_mismatch=sum(j!=k for j,k in zip(ts,a['tokens'])),max_dp=drift,
                av_relative_error=errs,status='PASS' if ok else 'REVIEW',package=rt.env['pilot_sha'],gpu=rt.env['gpu'])

def validate(d,a,digest):
    doc=json.loads((d/'state.json').read_bytes())
    files=json.loads((d/'done.json').read_bytes())
    assert set(files)=={'state.json','attention.npy.gz','block.npz'}
    assert doc['package']==digest and doc['job']==a['job'] and doc['shape']==[36,32,32,32+a['position_start']]
    for name,h in files.items():assert sha(d/name)==h,(d,name)
    return doc

def publish(rt,a,root):
    disk(root,raw_size(a))
    with tempfile.TemporaryDirectory(dir=root,prefix='inflight_') as tmp:
        d=Path(tmp)/'data';d.mkdir()
        with torch.inference_mode():doc=capture(rt,a,root,d)
        (d/'state.json').write_bytes(encode(doc).encode())
        manifest={p.name:sha(p) for p in d.iterdir()}
        (d/'done.json').write_text(encode(manifest),encoding='utf-8')
        disk(root)
        d.rename(root/'results'/a['job'])
    return doc

def main(root,cmd):
    assert __debug__
    data=jobs(root);disk(root)
    digest=(root/'package.sha256').read_text().strip()
    out=root/'results';out.mkdir(exist_ok=True)
    total=len(data)
    if cmd=='prepare':
        load(root,False)
        print('H162 verified sources |',total,'jobs | dense GiB',sum(map(raw_size,data.values()))/2**30,flush=True)
        return
    assert cmd in ('run','finish')
    done={}
    def progress():
        ok=sum(x['status']=='PASS' for x in done.values())
        counts={m:sum(x['mode']==m for x in done.values()) for m in 'QK'}
        text=f"H162 {len(done)}/{total} remaining={total-len(done)} PASS={ok} REVIEW={len(done)-ok} Q={counts['Q']} K={counts['K']} disk={shutil.disk_usage(root).free/2**30:.1f} GiB"
        atomic(root/'summary.txt',text+'\n');print(text,flush=True)
    for k,a in data.items():
        d=out/k
        if d.exists():
            done[k]=validate(d,a,digest)
            if len(done)%100==0:print('Verified',len(done),flush=True)
    progress()
    if cmd=='finish':
        assert len(done)==total
        import subprocess
        subprocess.run([sys.executable,'-I','-B','-u',str(root/'analysis.py'),str(root)],check=True)
        return
    if len(done)<total:
        rt=load(root,True)
        atomic(root/('environment_'+str(time.time_ns())+'.json'),encode(rt.env))
        for k,a in data.items():
            if k in done:continue
            print('Replay',k,a['mode'],a['uid'],a['position_start'],flush=True)
            done[k]=publish(rt,a,root)
            progress()
    atomic(root/'COLLECTED',str(total)+'\n')

if __name__=='__main__':main(Path(sys.argv[1]).resolve(),sys.argv[2])
