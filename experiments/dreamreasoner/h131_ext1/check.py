"""Local CLI smoke. Disk availability is simulated for CPU checks in the temporary tree only."""
import sys,tempfile,subprocess,hashlib,os,zipfile,runpy,types,shutil,json
from pathlib import Path
D=Path(__file__).resolve().parent
P=Path.home()/'Downloads'
H=D.parent/'h131_offline'
launch=(P/'H131_Pilot_ext1.sh').read_text()
assert (P/'H131_Pilot_ext1.txt').read_text()==launch
bootstrap=launch.split("<<'PY131'\n",1)[1].split('\nPY131\n')[0]
with tempfile.TemporaryDirectory() as t:
    o=Path(t)
    subprocess.run([sys.executable,'-I','-B','-',t],input=bootstrap,text=True,check=True)
    file=o/'worker.py'
    s="""import runpy,sys,shutil,types
shutil.disk_usage=lambda p:types.SimpleNamespace(free=100*2**30)
sys.argv=sys.argv[1:]
runpy.run_path(sys.argv[0],run_name='__main__')
"""
    cmd=[sys.executable,'-B','-c',s,str(file),t,'audit']
    subprocess.run(cmd,cwd=D.parent/'h115_full',check=True)
    assert '0/256' in (o/'summary.txt').read_text()
    print('original input validation OK',flush=True)
    import torch,numpy as np
    from types import SimpleNamespace
    sys.argv=[str(file),t,'audit'];w=runpy.run_path(str(file))['main'].__globals__
    w['guard']=lambda *args:None
    w['torch']=torch
    w['p']=SimpleNamespace(ids_where=lambda x:x[0].nonzero().flatten().tolist())
    w['init']()
    gen=SimpleNamespace(sample_with_temperature_topk_topp=lambda x,**kw:(x.argmax(-1),x.softmax(-1).amax(-1)))
    data=np.load(H/'plan_bf16.npy',mmap_mode='r')
    # Synthetic alternative logits; use real saved pre-state and observed A values.
    for i,j in enumerate(w['jobs'][:4]):
        ref=w['unpack'](w['trace'](j['key']).read_bytes())
        a,b=j['A'],j['B'];n=j['n'];mask=151666
        h=ref[n-1]['hidden']
        start=torch.zeros((1,32),dtype=torch.long);start[0,h]=mask
        v=torch.zeros((4,32,4096),dtype=torch.bfloat16)
        for side,pos in enumerate([a,b]):v[:,pos]=torch.from_numpy(data[i,side].copy()).view(torch.bfloat16)
        def native(block,**kw):
            assert not kw['store_kv']
            if int(block[0,b])!=mask:assert int(block[0,b])==j['tokB'] and block[0,a]==mask
            for ix,l in enumerate(w['layers']):w['hook'](l)(None,None,v[ix].unsqueeze(0))
            return SimpleNamespace(logits=torch.zeros(1,32,152064,dtype=torch.bfloat16))
        w['ctx']=dict(line=n-1,key=j['key'],ref=ref,mask=mask,gen=gen,last=n,wanted={n:j})
        for it in [n-1,n]:
            u=ref[it];h=u['hidden']
            if it==n:
                assert start[0,b]==mask
                start[0,a]=j['tokA']
            w['collect'](native,start,dict(store_kv=False))
            ids=torch.zeros_like(start);ids[0,h]=torch.tensor(u['tokens'])
            pr=torch.zeros_like(start,dtype=torch.bfloat16);pr[0,h]=torch.tensor(u['probs'],dtype=torch.bfloat16)
            take=torch.zeros_like(start,dtype=torch.bool);take[0,u['chosen']]=True
            try:w['record'](take,[None,start==mask,ids,pr],None,u['block']+100,u['step']-1,100,{})
            except w['Complete']:assert it==n
    subprocess.run(cmd,cwd=D.parent/'h115_full',check=True)
    assert '4/256' in (o/'summary.txt').read_text()
    print('Four CPU fixture forks and resume OK',flush=True)
    f=o/'results'/w['jobs'][0]['id']/'hidden.bf16'
    f.write_bytes(b'bad')
    p=subprocess.run(cmd,cwd=D.parent/'h115_full',capture_output=True,text=True)
    assert p.returncode and 'hidden.bf16' in p.stderr,p.stderr
    print('Detected damaged fixture OK')
