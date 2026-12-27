import hashlib,zipfile,sys,json,gzip,csv,io
from pathlib import Path
from tokenizers import Tokenizer
from huggingface_hub import hf_hub_download
D=Path(__file__).parent
Z=zipfile.ZipFile('h31.zip')
J=lambda n:json.loads(Z.read(n+'.json'))
for n,h in J('manifest').items():assert hashlib.sha256(Z.read(n)).hexdigest()==h,n
cfg=J('protocol');tok=Tokenizer.from_file(hf_hub_download(cfg['model'],'tokenizer.json',revision=cfg['revision'],local_files_only=True))
def dec(t):return tok.decode(t,skip_special_tokens=False)
def trace(n):
 with gzip.open(Z.open(n+'.jsonl.gz'),'rt') as f:
  for l in f:yield json.loads(l)
def cycle(t):
 for k in range(1,min(256,len(t)//3)+1):
  n=max(64,3*k)
  if t[-n:-k]==t[-n+k:]:
   j=len(t)-n
   while j and t[j-1]==t[j+k-1]:j-=1
   return j,k,dec(t[j:j+k])
 return -1,0,''
def diff(a,b):return next((i for i,(x,y) in enumerate(zip(a,b)) if x!=y),None)
rows=[]
for key in sorted(set(r['key'] for r in J('plan'))):
 base='source/'+key+('_h17' if key.startswith('omni') else '')
 t=J(base)['token_ids'];old=list(trace(base));c=J('source/'+key+'_control')['token_ids'];L=J(key+'_LastUndo')['token_ids'];R=J(key+'_Random')['token_ids']
 print(key,'H17',cycle(t)[:2],'control',len(c),'diff',diff(t,c),'RLdiff',diff(L,R),'same',L==R)
 for a in ['Random','LastUndo','FirstOff','Distant','Late','SameToken','TwoOff']:
  nm=key+'_'+a;d=J(nm);u=d['token_ids'];j=d['first'];i=d['id'];fd=diff(t,u);bgn,k,period=cycle(u)
  assert fd==d['first_diff'] and k==d['terminal'] and len(u)+d['discarded']==d['spent']<=24576
  e=[];comm={};n=0
  for n,x in enumerate(trace(nm),1):
   if j and n<=j:
    y=old[n-1];assert all(x[z]==y[z] for z in ['block','step','hidden','q','tokens']) and x['h17']==y['chosen']
   if x['h17']!=x['chosen']:e.append(n)
   for pos in x['chosen']:
    v=x['block']+pos;comm[v]=n
    if v<len(u):assert u[v]==x['tokens'][x['hidden'].index(pos)]
  assert n==d['passes'] and len(e)==d['edits'] and (e or [0])[0]==j
  r={z:d[z] for z in ['id','arm','onset','trigger','period','rollback','spent','pred','gold','correct','length','first_diff','first','via','limit','edits']};r.update(new_onset=bgn,new_period=k,cycle=period,control_diff=diff(c,u))
  if j:
   x=old[j-1];b=x['block'];h=x['hidden'];s=x['probs'];p=d['old_position'];q=d['position'];ix=h.index(q-b);iy=h.index(p-b)
   r.update(block=b,step=x['step'],hidden=len(h),p=p,q=q,token=dec([x['tokens'][ix]]),old=dec(t[q:q+1]),deferred=dec(t[p:p+1]),new=dec(u[p:p+1]),wait=comm.get(p,j)-j,rank=1+sum(v>s[ix] for v in s),prob=s[ix],native=s[iy],changed=sum(x!=y for x,y in zip(t[b:b+32],u[b:b+32])))
  if a in ('Random','LastUndo'):
   print(i,a[0],*(r.get(z) for z in 'first block p q hidden rank changed first_diff new_onset new_period length spent pred'.split()))
   f=fd if fd!=None else d['onset'];(D/f'{i}{a[0]}.txt').write_text(chr(10).join([str(r),d['prompt'], 'OLD '+dec(t[f-80:f+110]),'NEW '+dec(u[f-80:f+110]),'END '+dec(u[-200:]),'CYCLE '+dec(t[d['onset']:d['onset']+d['period']])]))
  rows.append(r)
with (D/'details.csv').open('w',newline='') as h:
 w=csv.DictWriter(h,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
print('verified',len(rows))