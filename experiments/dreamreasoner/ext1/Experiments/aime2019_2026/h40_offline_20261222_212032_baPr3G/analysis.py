import os,io,csv,gzip,json,hashlib,zipfile,math,sys
from collections import Counter
from pathlib import Path
import numpy as np
O=Path(__file__).resolve().parent
D=Path('dream_h35_bf_audit_24576_v1')
R=Path('h39_offline_20261222_211407_LZTTym.zip')
M=['qumix_k4v4','dllm_kvq_k4v4']
def sha(b):return hashlib.sha256(b).hexdigest()
def digest(f):
 with f.open('rb') as s:return hashlib.file_digest(s,'sha256').hexdigest()
def dump(n,x):(O/n).write_text(json.dumps(x,indent=2,ensure_ascii=False)+'\n',encoding='utf8')
def save(n,rows,fields):
 with (O/(n+'.csv')).open('w',newline='',encoding='utf-8-sig') as f:
  w=csv.DictWriter(f,fieldnames=list(fields));w.writeheader();w.writerows(rows)
def audit(j,src,blob):
 k=j['key'];t=json.loads(src)['token_ids']
 assert len(t)==j['length']<=24576 and sha(src)==j['source_sha'] and sha(blob)==j['source_trace'],k
 commits={};events=[];first=None;n=0
 with gzip.GzipFile(fileobj=io.BytesIO(blob)) as stream:
  for n,line in enumerate(stream,1):
   x=json.loads(line);h=x['hidden'];q=x['q'];ch=x['chosen'];p=x['probs'];b=x['block']
   assert h and q and ch and len(h)==len(set(h))==len(x['tokens'])==len(p) and set(q+ch)<=set(h)
   assert all(math.isfinite(a) for a in p)
   def token(i):return x['tokens'][h.index(i)]
   for pos in ch:
    assert b+pos>=0 and b+pos not in commits
    commits[b+pos]=token(pos)
   gate=b>=32 and len(q)==1 and len(h)>1 and max(p)<=.60 and max(p)-sorted(p)[-2]<=.02
   assert gate==('local' in x),(k,n)
   if not gate:
    assert ch==q
    continue
   a,=q;old,=ch;v=x['local_probs']
   assert len(v)==len(h)==len(x['local_tokens']) and all(math.isfinite(y) for y in v)
   l=h[min(range(len(h)),key=lambda i:(-v[i],h[i]!=a,h[i]))]
   gap=max(p)-sorted(p)[-2];margin=x['margin'];ratio=margin/(gap+.001)
   assert l==x['local'] and abs((max(v)-sorted(v)[-2])-margin)<1e-7
   assert old==(l if margin>=.01 else a)
   new=l if ratio>=1 else a
   kind='same' if old==new else 'add' if old==a else 'drop'
   event=dict(key=k,ds=j['ds'],mode=j['mode'],id=j['id'],pass_id=n,block=b,step=x['step'],
    q=a,local=l,chosen=old,ratio_pos=new,old_abs=b+old,new_abs=b+new,old_token=token(old),new_token=token(new),
    gap=gap,margin=margin,ratio=ratio,proposed=int(a!=l),accepted=int(old!=a),ratio_accepted=int(new!=a),
    kind=kind,first=int(kind!='same' and first is None),frozen_only=int(first is not None))
   events.append(event)
   if event['first']:first=dict(event=event,state=x)
 assert (n,len(events),sum(e['accepted'] for e in events))==(j['passes'],j['checks'],j['swaps']),k
 assert all(commits.get(i)==v for i,v in enumerate(t)),k
 return events,first
def main():
 assert __debug__ and os.environ.get('CUDA_VISIBLE_DEVICES')==''
 zpath=D/'h35.zip';s=digest(zpath);r=digest(R)
 print('CPU only',sys.version,np.__version__,'H35',s,'H39',r)
 assert s=='0694b473b1c8b857f25a4367cb5aa12ffe1a3fc397fae9aa949e6df86f9f6253'
 assert json.loads((D/'FINISHED').read_bytes())==dict(checked=226,sha256=s)
 assert r=='7b594764c6f50617f7c5991aec25941e740f2a19e85ecb6c61a25884556e7fe7'
 dump('protocol.json',dict(H35=str(zpath),H35_sha=s,H39=str(R),H39_sha=r,cap=24576,block=32,threshold=.9,
  rule='H17 gate unchanged. Replace margin>=0.01 by margin/(gap+0.001)>=1. Use Q token at selected position.',
  reuse='Identical selected positions on every pass, same deterministic execution. After first divergence diagnostic only.'))
 with zipfile.ZipFile(R) as z:
  refs=csv.DictReader(io.StringIO(z.read('events.csv').decode('utf-8-sig')))
  with np.load(io.BytesIO(z.read('decisions.npz')),allow_pickle=False) as masks:
   old=masks['H17'];new=masks['ratio_1']
 assert old.shape==new.shape==(31138,)
 rows=[];checks=[]
 with zipfile.ZipFile(zpath) as z,zipfile.ZipFile(O/'reused.zip','x',zipfile.ZIP_DEFLATED) as out,gzip.open(O/'first_states.jsonl.gz','wt',encoding='utf8') as states:
  sums=json.loads(z.read('manifest.json'))
  def get(name):
   raw=z.read(name);assert sha(raw)==sums[name],name
   return raw
  jobs=json.loads(get('plan.json'));dump('source_plan.json',jobs)
  (O/'source_protocol.json').write_bytes(get('protocol.json'))
  assert len(jobs)==len({j['key'] for j in jobs})==226
  assert len({(j['ds'],j['id']) for j in jobs})==113
  for ix,j in enumerate(jobs,1):
   k=j['key'];assert k==f"{j['ds']}_{j['id']}_{j['mode']}"
   src=get('source/'+k+'.json');blob=get('source/'+k+'.jsonl.gz')
   events,first=audit(j,src,blob)
   for e in events:
    ref=next(refs);i=len(checks)
    assert ref['key']==k and all(int(ref[f])==e[f] for f in ('pass_id','block','step','q','local','chosen','accepted','proposed')),(k,i)
    assert all(abs(float(ref[f])-e[f])<1e-10 for f in ('gap','margin','ratio')),(k,i)
    assert (old[i],new[i])==(e['accepted'],e['ratio_accepted']),(k,i)
    checks.append(e)
   if first:
    states.write(json.dumps(first,separators=(',',':'))+'\n')
   else:
    out.writestr(k+'.json',src);out.writestr(k+'.jsonl.gz',blob)
   f=first['event'] if first else {}
   rows.append(dict(**j,action='run' if first else 'reuse',ratio_correct=None if first else j['h17'],
    matched_passes=f.get('pass_id',j['passes']+1)-1,first_kind=f.get('kind','none'),
    **{'first_'+v:f.get(v) for v in ('pass_id','block','step','old_abs','new_abs','old_token','new_token','gap','margin','ratio')},
    frozen_add=sum(e['kind']=='add' for e in events),frozen_drop=sum(e['kind']=='drop' for e in events),
    frozen_ratio_swaps=sum(e['ratio_accepted'] for e in events)))
   if ix%20==0:print('Verified',ix,'/226 | reuse',sum(t['action']=='reuse' for t in rows))
 assert next(refs,None) is None and len(checks)==31138 and sum(j['passes'] for j in rows)==756531
 assert sum(e['proposed'] for e in checks)==11128
 for m,target in zip(M,[(15417,3981,4113),(15721,3027,3213)]):
  sub=[j for j in rows if j['mode']==m]
  assert Counter(j['ds'] for j in sub)==dict(aime=83,omni=30)
  assert tuple(sum(j[f] for j in sub) for f in ('checks','swaps','frozen_ratio_swaps'))==target
 reuse=[t for t in rows if t['action']=='reuse'];run=[t for t in rows if t['action']=='run']
 with zipfile.ZipFile(O/'reused.zip') as z:
  assert len(z.namelist())==2*len(reuse)
  for t in reuse:
   assert sha(z.read(t['key']+'.json'))==t['source_sha'] and sha(z.read(t['key']+'.jsonl.gz'))==t['source_trace']
 save('checks',checks,checks[0]);save('differences',[e for e in checks if e['kind']!='same'],checks[0])
 save('first_divergence',[e for e in checks if e['first']],checks[0])
 for name,sub in [('per_id',rows),('reuse',reuse),('need_gpu',run)]:save(name,sub,rows[0])
 dump('plan.json',rows);dump('pending.json',run)
 summary=[]
 print('Verified 226/226 | 756531 passes | 31138 checks | H17 7008 -> Ratio-1 7326 on frozen states')
 for m in M+['all']:
  for ds in ['aime','omni','all']:
   a=[t for t in rows if m in ('all',t['mode']) and ds in ('all',t['ds'])]
   c=Counter(t['first_kind'] for t in a);n=c['none']
   cost=lambda lst:sum(t['checks']+t['passes'] for t in lst)
   avoided=cost([t for t in a if t['action']=='reuse'])
   summary.append(dict(mode=m,ds=ds,total=len(a),reuse=n,run=len(a)-n,first_add=c['add'],first_drop=c['drop'],
    saved_h17_passes_plus_checks=avoided,total_h17_passes_plus_checks=cost(a)))
   print(m,ds,'reuse',n,'/',len(a),f'({100*n/len(a):.1f}%)','need GPU',len(a)-n,'first add/drop',c['add'],c['drop'],'saved H17 passes+checks',avoided,'/',cost(a))
 save('summary',summary,summary[0])
 both=Counter((t['ds'],t['id']) for t in reuse)
 print('Tasks reusable on both',sum(v==2 for v in both.values()),'on one',sum(v==1 for v in both.values()),'neither',113-len(both))
 print('TOTAL reuse',len(reuse),'need generation',len(run),'of 226')
 print('No GPU launched. No accuracy estimate for changed trajectories. Work counts are not GPU time.')
 (O/'README.txt').write_text("""H40 offline. Read protocol.json. Source files are unchanged. reused.zip contains original H17 records and traces, not new runs. Original metadata remains H17. See per_id.csv for mappings. pending.json contains jobs requiring new generation. All original job fields including length, swaps, terminal, grade and outcome describe H17. Only ratio_correct on reused rows transfers. No result is imputed on divergent paths. pass_id starts at 1. Absolute positions start at 0. First divergence includes the shared state. frozen_only=1 marks subsequent counterfactual checks on H17 states. No prefix savings are counted. The model, prompt, decoding, numerical precision and tie rules must stay identical for reuse.""",encoding='utf8')
if __name__=='__main__':main()
