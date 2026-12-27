import os,re,sys,math,io,csv,gzip,zipfile,hashlib,json,traceback,time,platform
from pathlib import Path
from collections import Counter
import numpy as np
B=Path.cwd();O=Path(__file__).resolve().parent
assert os.environ['CUDA_VISIBLE_DEVICES']==''
T=Path('/tmp')/f'evgeniystep-dream-{os.getuid()}-v1'
if T.exists():assert T.stat().st_uid==os.getuid() and not T.is_symlink() and not (T.stat().st_mode&0o077)
sha=lambda b:hashlib.sha256(b).hexdigest()
def digest(f):
 with f.open('rb') as s:return hashlib.file_digest(s,'sha256').hexdigest()
def save(n,r):
 with (O/(n+'.csv')).open('w',encoding='utf-8-sig',newline='') as h:
    w=csv.DictWriter(h,fieldnames=list(dict.fromkeys(k for t in r for k in t)) or ['id']);w.writeheader();w.writerows(r)
def enc(x):return json.dumps(x,ensure_ascii=True,allow_nan=False)
def parse(b):return list(csv.DictReader(io.StringIO(b.decode('utf-8-sig'))))
def trace(f):return f.with_suffix('.jsonl.gz')
def path(f):
 f=Path(f)
 if not f.is_absolute():f=B/f
 if f.is_file():return f
 if f.is_relative_to(T):return B/f.relative_to(T)
 if f.is_relative_to(B):return T/f.relative_to(B)
 return f
def root(n):return T/n if (T/n/'protocol.json').is_file() else B/n
def exact(w,l):
 n=w+l;return min(1.,2*sum(math.comb(n,k) for k in range(min(w,l)+1))/2**n)
source=B/'h51_offline_20261225_132858_a6pjjh'
archive=source.with_suffix('.zip')
if archive.exists():
 z=zipfile.ZipFile(archive);manifest=z.read('SHA256.txt')
else:
 manifest=(source/'SHA256.txt').read_bytes();z=None
sums={n:h for h,n in (s.split('  ',1) for s in manifest.decode().splitlines())}
def get(n):
 b=z.read(n) if z else (source/n).read_bytes()
 assert sha(b)==sums[n],n
 (O/('h51_'+n)).write_bytes(b);return parse(b)
def key(r):return r['ds'],r['id']
keep={'aime83','new181','pilot20','math500','lcb175'}
matched=get('matched.csv')
suite=[r for r in matched if r['endpoint']=='rewind' and r['group'] in keep]
for r in suite:
 for k in ('q0','q1','k0','k1'):r[k]=int(r[k]);assert r[k] in (0,1)
 r.update(discord=int(r['q0']!=r['k0']),discord_after=int(r['q1']!=r['k1']))
selected=[r for r in suite if r['discord']]
assert len(suite)==len(set(map(key,suite)))==710 and len(selected)==77
assert [sum(r[k] for r in selected) for k in ('q0','k0','q1','k1')]==[27,50,52,51]
save('selected77',selected);save('suite710',suite)
branches={(r['ds'],r['id'],r['mode'],r['arm']):r for r in get('branches.csv')}
old={r['key']:r for r in get('native.csv')}
bf={key(r):r for r in get('bf16.csv')}

raw=z.read('math_plan.json') if z else (source/'math_plan.json').read_bytes()
assert sha(raw)==sums['math_plan.json']
mathid={r['id']:int(r['index']) for r in json.loads(raw)}
P=B/'dream_qumix_k4v4_math500_native_b32_t09_g16384_v1'
L=root('dream_h23_lcb_v6_175_k4v4_24576_v1')
U=root('dream_h45_omni201_k4v4_h17_h34d_24576_v1')
R=B/'dream_h37_native_rewind_24576_v2'
Q,K='qumix_k4v4','dllm_kvq_k4v4'
d34=B/'dream_h34_rewind_24576_v1/h34.zip'
arc=None
def rewind34(stem):
 global arc
 if arc is None:
    assert digest(d34)=='4aa1a0a8fa29f2d2eaccc9735c12b72d36510480b39240b4a7a021fc2e5c8f76'
    arc=zipfile.ZipFile(d34)
 return arc.read(stem+'.json'),arc.read(stem+'.jsonl.gz')
def sets(v):
 return [('All',v)]+[(s,[r for r in v if r['ds'] in d]) for s,d in [('AIME',['aime']),('Omni',['omni','omni201']),('MATH',['math']),('LCB',['lcb'])]]
change=[]
for name,v in sets(suite):
 a=sum(r['discord'] and not r['discord_after'] for r in v)
 b=sum(r['discord_after'] and not r['discord'] for r in v)
 t=dict(dataset=name,n=len(v),before=sum(r['discord'] for r in v),after=sum(r['discord_after'] for r in v),resolved=a,created=b,both_correct=sum(r['discord'] and r['q1']==r['k1']==1 for r in v),both_wrong=sum(r['discord'] and r['q1']==r['k1']==0 for r in v),switched=sum(r['discord'] and r['discord_after'] and r['q1']!=r['q0'] for r in v),p=exact(a,b))
 change.append(t);print('Correctness only',t)
save('discordance',change)
def tokenizer(cfg):
 from tokenizers import Tokenizer
 from huggingface_hub import hf_hub_download
 paths=[Path(cfg['model'])/'tokenizer.json',Path('../aime90_loop_audit_98d1hpob/tokenizer.json'),Path.home()/'.cache/huggingface/hub'/('models--'+cfg['model'].replace('/','--'))/'snapshots'/cfg['revision']/'tokenizer.json']
 try:paths.append(Path(hf_hub_download(cfg['model'],'tokenizer.json',revision=cfg['revision'],local_files_only=True)))
 except Exception:pass
 for f in paths:
  if f.is_file() and sha(f.read_bytes())=='b2f85729378b484c6e835481e4a21c887aa3e53139070d5efea962c2f9ab2866':
   print('Tokenizer SHA256',sha(f.read_bytes()));return Tokenizer.from_file(str(f))
 raise RuntimeError('No matching offline DreamReasoner tokenizer')

tok=None
try:
 cfg=json.loads((B/'dream_h35_bf_audit_24576_v1/protocol.json').read_bytes())
 tok=tokenizer(cfg)
except Exception as e:print('Optional tokenizer unavailable',repr(e))
def unpack(x):
 for k in ('row','metrics','generation','result','record','output'):
    if isinstance(x.get(k),dict):x={**x[k],**x}
 return next((x[k] for k in ('token_ids','generated_ids','output_ids','gen_ids','generated_token_ids','tokens') if isinstance(x.get(k),list)),None)
def readbase(r,m,arm):
 ds,i=key(r);v=branches[ds,i,m,arm]
 assert v['input_sha']
 f=path(v['input']);raw=f.read_bytes();assert sha(raw)==v['input_sha'],f
 x=json.loads(raw);t=unpack(x);assert t
 blob=trace(f).read_bytes() if v['trace_sha'] else None
 if blob:assert sha(blob)==v['trace_sha']
 if arm=='native' and ds=='aime':x,t=extend(old[v['case']],x,t)
 return dict(x=x,t=t,blob=blob,file=str(f),raw=sha(raw),v=v)
def extend(v,x,t):
 if v['extension']:
    b=path(v['extension']).read_bytes();assert sha(b)==v['extension_sha']
    x=json.loads(b);u=x['token_ids'];assert u[:len(t)]==t;t=u
 return x,t
def readD(a):
 v=a['v']
 if not v.get('D_trace'):return a
 src=v['evidence']
 if src=='H34-D':
    stem=v['case']+'_D';raw,blob=rewind34(stem);f=str(d34)+'!'+stem
 else:
    if src=='H37':f=R/(v['case']+'.json')
    else:
        assert src in ('H43-D','H45-D')
        f=Path(a['file']).with_name(a['x']['key']+'_D.json')
    f=path(f);raw=f.read_bytes();blob=trace(f).read_bytes()
 x=json.loads(raw);assert sha(blob)==v['D_trace']==x['trace_sha']
 if src in ('H37','H34-D'):assert x['source_sha']==a['raw']
 else:assert x['plan']['source_trace']==sha(a['blob'])
 return dict(x=x,t=x['token_ids'],blob=blob,file=str(f),raw=sha(raw),v=v)
def readbf(r):
 ds,i=key(r);v=bf[ds,i]
 if v['origin'] in ('missing','legacy_unverified','review'):return None
 if ds in ('aime','omni'):
    u=old[f'{ds}_{i}_bf16'];f=path(u['file']);expected=u['json_sha']
 else:
    f=path({'omni201':U/'results'/(i+'_bf16_base.json'),'lcb':L/(i+'_bf16.json'),'math':P/('%03d_bf16.json'%mathid.get(i,-1))}[ds])
    expected=v['sha']
 if not expected:return None
 raw=f.read_bytes();assert sha(raw)==expected
 x=json.loads(raw);t=unpack(x)
 if not t:return None
 if ds=='aime':x,t=extend(u,x,t)
 if ds=='math' and len(t)>=16384:return None
 g=trace(f);h=x.get('trace_sha',x.get('trace_sha256')) if ds not in ('aime','omni') else v['sha']
 blob=g.read_bytes() if g.is_file() and h else None
 if blob:assert sha(blob)==h
 return dict(x=x,t=t,blob=blob,file=str(f),raw=sha(raw))


design=dict(source=str(source),manifest=sha(manifest),seed=53001,primary='H51 rewind cohort: mean paired difference in change in multiset Dice5 against native BF16 (Q1-Q0)-(K1-K0). Full outputs. All readable five-way matches.',secondary='Plain on own matched cohort and common IDs, baseline grades, BF correct, loops, length and matched windows. Sign flip assumes symmetry, paired bootstrap stratified by source. Exploratory, post H52. No cross-suite deduplication. No causal inference. No new grades.',window='Plain: 256 output positions from block AFTER later first accepted H17 edit, both models must edit. Same offsets in all five. Exclude final answers when verifiable. Not actual chronological generation order.',limitations='Legacy EOS conditional. Timing in recorded passes, not wall time. Terminal repeat proxy: period <=256 over max(64,3 periods). Missing inputs excluded and reported.',python=platform.python_version(),numpy=np.__version__)
(O/'design.json').write_text(enc(design))
(O/'h51_math_plan.json').write_bytes(raw)
(O/'h51_SHA256.txt').write_bytes(manifest)
plain={key(r):r for r in matched if r['endpoint']=='plain' and r['group'] in keep}
rew={key(r):r for r in suite}
ids=sorted(set(plain)|set(rew))
issues=[];inventory=[];rows=[];timing=[];missing=[]
def problem(tag):issues.append(dict(case=case,stage=tag,detail=traceback.format_exc()))
def repeat(t):
 return next((k for k in range(1,min(256,len(t)//3)+1) if len(t)>=max(64,3*k) and t[-max(64,3*k):-k]==t[-max(64,3*k)+k:]),0)
def grams(t):return Counter(zip(t,t[1:],t[2:],t[3:],t[4:]))
def dice(a,b):
 den=a.total()+b.total()
 return 2*sum((a&b).values())/den if den else None
def cut(t):
 if tok is None:return None
 s=tok.decode(t,skip_special_tokens=False)
 hits=[s.find(y) for y in ('</think>',r'\boxed',r'\fbox')]
 if ds=='lcb':hits.append(s.find(chr(96)*3))
 if not any(j>=0 for j in hits):return None
 j=min(j for j in hits if j>=0)
 lo=0;hi=len(t)
 while hi-lo>1:
    m=(lo+hi)//2
    if s.startswith(tok.decode(t[:m],skip_special_tokens=False)) and len(tok.decode(t[:m],skip_special_tokens=False))<=j:lo=m
    else:hi=m
 return lo
def order(blob,t):
 seen=set();seq=[];first=None
 for num,line in enumerate(gzip.GzipFile(fileobj=io.BytesIO(blob)),1):
    x=json.loads(line)
    if isinstance(x,list):b,step,q,_,ch,h,u,pr=x[:8]
    else:b,step,q,ch,h,u=(x[k] for k in ('block','step','q','chosen','hidden','tokens'))
    pos=tuple(sorted(b+p for p in ch if 0<=b+p<len(t)))
    if not pos:continue
    for p in pos:
        assert p not in seen and u[h.index(p-b)]==t[p],(num,p)
        seen.add(p)
    if first is None and set(q)!=set(ch):first=(num,b,step)
    seq.append((num,pos,tuple(t[p] for p in pos)))
 assert seen and max(seen)+1==len(seen)
 return seq,first
def prepare(a,tag):
 t=a['t'];assert 5<=len(t)<=24576
 meta=dict(case=case,tag=tag,source=a['file'],json_sha=a['raw'],trace_sha=sha(a['blob']) if a['blob'] else None,n=len(t),period=repeat(t),cut=cut(t))
 seq=[];first=None
 if tag in ('Q0','Q1','K0','K1') and a['blob']:
    try:seq,first=order(a['blob'],t)
    except Exception:problem(tag+'_order')
 meta.update(passes=len(seq),first=first)
 inventory.append(meta);paths.write(enc(dict(meta,tokens=t))+'\n')
 return dict(t=t,g=grams(t),seq=seq,**meta)
def score(v,name,gs):
 for j,p in enumerate('Q0 Q1 K0 K1'.split()):
    v[name+p]=dice(gs[j],gs[4])
 for p in 'QK':v[name+p]=v[name+p+'1']-v[name+p+'0']
 v[name+'diff']=v[name+'Q']-v[name+'K']
print('H53 IDs',len(ids),'plain',len(plain),'rewind',len(rew),flush=True)
with gzip.open(O/'paths.jsonl.gz','wt',encoding='utf8',compresslevel=2) as paths,(O/'checkpoint.jsonl').open('w') as ck:
 for num,idx in enumerate(ids,1):
    ds,i=idx;case=ds+'_'+i;obj={};r=rew.get(idx,plain.get(idx))
    for p,m in [('Q',Q),('K',K)]:
        for ar,c in [('native','0'),('h17','1')]:
            tag=p+c
            try:
                a=readbase(r,m,ar)
                obj[tag]=prepare(a,tag)
                if idx in rew:
                    assert int(a['v']['after_D'])==rew[idx][tag.lower()]
                    obj[tag+'D']=prepare(readD(a),tag+'D') if a['v'].get('D_trace') else obj[tag]
            except Exception:problem(tag)
    try:
        b=readbf(r)
        if b:obj['BF']=prepare(b,'BF')
    except Exception:problem('BF')
    tm=dict(case=case,ds=ds,id=i)
    for p in 'QK':
        x=obj.get(p+'1',{}).get('first')
        if x:tm.update({p+'_pass':x[0],p+'_block':x[1]})
    for left,right in [('Q0','K0'),('Q0','Q1'),('K0','K1')]:
        u=obj.get(left,{}).get('seq');v=obj.get(right,{}).get('seq')
        if not u or not v:continue
        for a,b in zip(u,v):
            if a[1:]!=b[1:]:
                tm[left+right+'_split']=a[0];tm[left+right+'_type']='position' if a[1]!=b[1] else 'token'
                if right=='K0':
                    for p,step in zip('QK',[a[0],b[0]]):
                        if p+'_pass' in tm:tm[p+'_relative']=tm[p+'_pass']-step
                break
    timing.append(tm)
    for ep,table,suf in [('rewind',rew,'D'),('plain',plain,'')]:
        if idx not in table:continue
        rr=table[idx];tags=[p+suf for p in ('Q0','Q1','K0','K1')]+['BF']
        lack=[k for k in tags if k not in obj]
        if lack:
            missing.append(dict(case=case,endpoint=ep,missing=enc(lack),bf_origin=rr.get('bf_origin')));continue
        g=[obj[k] for k in tags]
        v=dict(case=case,ds=ds,id=i,endpoint=ep,bf=rr['bf'],legacy=rr.get('legacy'),selected77=int(idx in rew and rew[idx]['discord']),common=int(idx in plain and idx in rew),**{k:int(rr[k]) for k in ('q0','q1','k0','k1')})
        v.update(start=str(v['q0'])+str(v['k0']),clean=int(not any(x['period'] for x in g)),bf_len=len(g[-1]['t']))
        score(v,'full',[x['g'] for x in g])
        n=min(len(x['t']) for x in g);v['min_len']=n
        score(v,'equal',[grams(x['t'][:n]) for x in g])
        if all(x['cut'] for x in g):
            n=min(x['cut'] for x in g)
            if n>=256:
                score(v,'body',[grams(x['t'][:n]) for x in g])
                if ep=='plain' and 'Q_block' in tm and 'K_block' in tm:
                    start=max(tm['Q_block'],tm['K_block'])+32
                    if start>=0 and n>=start+256:
                        v['window_start']=start
                        score(v,'post',[grams(x['t'][start:start+256]) for x in g])
        rows.append(v);ck.write(enc(v)+'\n');ck.flush()
    if num%25==0 or num==len(ids):print('Checked',num,'/',len(ids),'missing endpoints',len(missing),'issues',len(issues))
for name,lst in [('paths',inventory),('pairs',rows),('timing',timing),('missing',missing),('errors',issues)]:save(name,lst)
for e in issues[:3]:print(e)
for p in 'QK':
 t=[v[p+'_relative'] for v in timing if p+'_relative' in v]
 print(p,'first edit before/at/after Q-K split',sum(x<0 for x in t),t.count(0),sum(x>0 for x in t),'eligible',len(t))

rng=np.random.default_rng(53001);stats=[];outcomes=[]
def summarize(g,ep,group,m):
 g=[v for v in g if m+'diff' in v];n=len(g)
 if not n:return
 a=np.array([[v[m+k] for k in ('Q0','Q1','K0','K1','Q','K','diff')] for v in g])
 d=a[:,-1];N=20000 if group=='All' else 5000
 z=np.zeros(N);count=0
 for start in range(0,N,250):
    h=min(250,N-start)
    count+=int((np.abs((rng.choice([-1,1],(h,n))*d).sum(1))>=abs(d.sum())-1e-12).sum())
 for ds0 in sorted(set(v['ds'] for v in g)):
    t=d[[v['ds']==ds0 for v in g]]
    for start in range(0,N,250):
        z[start:start+250]+=rng.choice(t,(min(250,N-start),len(t))).sum(1)
 lo,hi=np.percentile(z/n,[2.5,97.5])
 w=int((d>1e-12).sum());l=int((d< -1e-12).sum())
 s=dict(endpoint=ep,subset=group,metric=m,n=n,**dict(zip(('Q0','Q1','K0','K1','Q','K','diff'),a.mean(0))),lo=lo,hi=hi,p_flip=(1+count)/(1+N),p_sign=exact(w,l),W=w,L=l,T=n-w-l,draws=N)
 stats.append(s)
 if group=='All' or m=='full':
    print(ep,group,m,n,'Q %.4f -> %.4f K %.4f -> %.4f diff %+.5f CI [%.5f,%.5f] p %.5g'%(*a.mean(0)[:4],d.mean(),lo,hi,s['p_flip']))
for ep in ('rewind','plain'):
 v=[r for r in rows if r['endpoint']==ep]
 print(ep,'usable',len(v),'of',len(rew if ep=='rewind' else plain))
 subsets=sets(v)+[(lab,[r for r in v if r['start']==s]) for s,lab in [('00','both_wrong'),('11','both_right'),('10','Q_only'),('01','K_only')]]
 subsets+=[(lab,[r for r in v if f(r)]) for lab,f in [('selected77',lambda r:r['selected77']),('remaining_rewind',lambda r:(r['ds'],r['id']) in rew and not r['selected77']),('no_repeat',lambda r:r['clean']),('BF_right',lambda r:r['bf']=='1'),('BF_wrong',lambda r:r['bf']=='0'),('BF_short',lambda r:r['bf_len']<4096),('BF_long',lambda r:r['bf_len']>=4096),('common',lambda r:r['common']),('no_legacy',lambda r:r['legacy']=='0' and r['ds']!='math')]]
 for lab,g in subsets:
    for m in ['full','equal','body','post']:summarize(g,ep,lab,m)
    for p in 'QK':
        for s in ('00','01','10','11'):
            a=[r['full'+p] for r in g if str(r[p.lower()+'0'])+str(r[p.lower()+'1'])==s]
            if a:outcomes.append(dict(endpoint=ep,subset=lab,mode=p,transition=s,n=len(a),mean=np.mean(a),median=np.median(a),up=sum(x>0 for x in a),down=sum(x<0 for x in a)))
save('summary',stats);save('outcomes',outcomes)
print('Positive diff favors QuMix in similarity change, not accuracy. Unadjusted exploratory tests. No candidate execution.')
assert any(r['endpoint']=='rewind' for r in rows), 'No readable matched rewind paths'
print('STATUS', 'PARTIAL_REVIEW' if issues or missing else 'COMPLETE','see missing.csv and errors.csv')



