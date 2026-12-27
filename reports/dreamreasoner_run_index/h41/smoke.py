from pathlib import Path
import tempfile,hashlib,gzip,json,io,csv,subprocess,sys,zipfile,os
import numpy as np
enc=lambda x:json.dumps(x).encode()
sha=lambda b:hashlib.sha256(b).hexdigest()
code=Path('analysis.py').read_text()
with tempfile.TemporaryDirectory() as tmp:
 d=Path(tmp);H=d/'dream_h35_bf_audit_24576_v1';H.mkdir()
 zfile=H/'h35.zip';rfile=d/'h39_offline_20261222_211407_LZTTym.zip'
 jobs=[];events=[];old=[];new=[];sums={}
 with zipfile.ZipFile(zfile,'w') as z:
  def add(n,b):sums[n]=sha(b);z.writestr(n,b)
  for n in ('per_id.csv','summary.txt','per_id_bands.csv','protocol.json'):add(n,b'{}')
  for m in ['qumix_k4v4','dllm_kvq_k4v4']:
   for i in range(113):
    k=m+str(i);ds='aime' if i<83 else 'omni';rows=[]
    for n in range(1,5):
     h=[0,1] if n==1 else [0,1,2]
     l=1 if n==1 else 2 if n!=4 else 0
     probs=[.4,.395,.2][:len(h)]
     v=1 if n==1 else 2
     loc=[.1]*len(h);loc[l]=.108 if n==3 else .15
     bf=[.2]*len(h);bf[v]=.5
     ch=l if n<3 else 0
     x=dict(n=n,block=64,step=n,hidden=h,q=[0],chosen=[ch],probs=probs,gate=True,bf_probs=bf,local_probs=loc,local=l,
      tokens=h,bf_tokens=h,category='fixed' if ch else 'miss',bf_top=v,tie=False,same_candidates=True,count_changed=False,margin=max(loc)-.1,q_gap=.005,bf_margin=.3)
     rows.append(enc(x));events.append(dict(key=k,pass_id=n,q=0,chosen=ch,local=l,bf=v,accepted=int(bool(ch)),proposed=int(l!=0)))
     old.append(int(bool(ch)));new.append(int(l!=0))
    j=dict(key=k,id=i,ds=ds,mode=m,outcome='',control=0,h17=1,grade='',length=50,terminal=0,passes=4,checks=4,swaps=2,source_trace=sha(b'{}'),source_sha=sha(b'{}'))
    jobs.append(j);blob=gzip.compress(b'\n'.join(rows))
    add(k+'.jsonl.gz',blob);add('source/'+k+'.json',b'{}');add('source/'+k+'.jsonl.gz',b'{}')
    add(k+'.json',enc(dict(job=j,protocol=sha(b'{}'),trace_sha=sha(blob),passes=4,stats=dict(gate=dict(n=4,swaps=2,fixed=2,miss=2,h_match=2)))))
  add('plan.json',enc(jobs));z.writestr('manifest.json',enc(sums))
 (H/'FINISHED').write_bytes(enc(dict(checked=226,sha256=sha(zfile.read_bytes()))))
 with zipfile.ZipFile(rfile,'w') as z:
  a=io.StringIO();w=csv.DictWriter(a,fieldnames=events[0]);w.writeheader();w.writerows(events);z.writestr('events.csv',a.getvalue())
  b=io.BytesIO();np.savez(b,H17=old,ratio_1=new);z.writestr('decisions.npz',b.getvalue())
 for a,b in [('0694b473b1c8b857f25a4367cb5aa12ffe1a3fc397fae9aa949e6df86f9f6253',sha(zfile.read_bytes())),('7b594764c6f50617f7c5991aec25941e740f2a19e85ecb6c61a25884556e7fe7',sha(rfile.read_bytes())),('15417,3981,2216,1330','452,226,226,0'),('15721,3027,1758,1098','452,226,226,0'),('756531','904'),('31138','904'),('11128','678'),('4113,3213','339,339')]:code=code.replace(a,b)
 (d/'analysis.py').write_text(code)
 subprocess.run([sys.executable,'-I','analysis.py'],cwd=d,env=dict(os.environ,CUDA_VISIBLE_DEVICES=''),check=True)
 tests=list(csv.DictReader((d/'tests.csv').open(encoding='utf-8-sig')))
 assert len(tests)==8
 for t in tests:assert float(t['delta_pp'])==({'H17':25,'Ratio1':50}[t['policy']])*(.5 if t['vs']=='random' else 1)
 print('OK')

