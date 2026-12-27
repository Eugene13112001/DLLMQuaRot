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
suite=[r for r in get('matched.csv') if r['endpoint']=='rewind' and r['group'] in keep]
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
design=dict(source=str(source),manifest_sha=sha(manifest),seed=20261225,selection='77/710 H51 rewind discordant baseline grades. Same IDs throughout. Selection guarantees baseline grade disagreement. All 710 for changes in grade disagreement.',primary='Change in shared committed positions before first different commit on retained native+D vs H17+D paths. Truncated ties censored, absent traces never filled. Strict secondary comparison without D.',metrics='LCP exact output tokens, multiset 5-gram Dice, position-only group prefix and same-state consecutive commit prefix; compare within-block order including simultaneous reveals on common first <=512 recorded positions. After split descriptive only. Mean/median and sign test of changes, 20000 stratified paired bootstraps of mean. No cross-dataset dedup.',limits='Exploratory post-selection; no claims of statistical or causal generalization. BF16 is native reference without D. Legacy math EOS conditional. Extracted answers are literal, code fence exact, not semantic equivalence. No GPU or new grades.',python=platform.python_version())
(O/'design.json').write_text(enc(design))
print('Selected',Counter(r['ds'] for r in selected))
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
def answer(x,t,ds):
 text=x.get('raw_text') or x.get('text') or ''
 if not text and tok:text=tok.decode(t,skip_special_tokens=False)
 if ds=='lcb':
    if '<think>' in text and '</think>' not in text:return None
    s=re.findall(r'(?ims)^[ \t]*\x60{3}[ \t]*(?:python3?|py)?[ \t]*\r?\n(.*?)^[ \t]*\x60{3}',text.rsplit('</think>',1)[-1])
    return s[-1].strip() if s and s[-1].strip() else None
 for m in reversed(list(re.finditer(r'\\boxed\s*\{',text))):
    depth=1
    for j in range(m.end(),len(text)):
        depth+=(text[j]=='{')-(text[j]=='}')
        if not depth:return text[m.end():j].strip() or None
 for f in ('pred','prediction','extracted_answer','model_answer'):
    if x.get(f)!=None and str(x[f]).strip() not in ('','None','null'):return str(x[f]).strip()
 return None
def unpack(x):
 for k in ('row','metrics','generation','result','record','output'):
    if isinstance(x.get(k),dict):x={**x[k],**x}
 return next((x[k] for k in ('token_ids','generated_ids','output_ids','gen_ids','generated_token_ids','tokens') if isinstance(x.get(k),list)),None)
def readbase(r,m,arm):
 ds,i=key(r);v=branches[ds,i,m,arm]
 assert v['decision']=='reuse'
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
 if v['origin']=='missing':return None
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

issues=[];inventory=[];comparisons=[];wide=[];gaps=[]
def problem(tag):issues.append(dict(case=case,stage=tag,detail=traceback.format_exc()))
def parse_order(blob,t):
 order=[];seen=set();ranks={}
 for num,line in enumerate(gzip.GzipFile(fileobj=io.BytesIO(blob))):
    x=json.loads(line)
    if isinstance(x,list):b,step,q,_,ch,h,u,pr=x[:8]
    else:b,step,q,ch,h,u,pr=(x[k] for k in ('block','step','q','chosen','hidden','tokens','probs'))
    pos=tuple(sorted(b+p for p in ch if 0<=b+p<len(t)))
    if not pos:continue
    for p in pos:
        assert p not in seen and u[h.index(p-b)]==t[p],(num,p)
        seen.add(p)
        if p<512:ranks[p]=(b,num)
    order.append(pos)
 assert seen and max(seen)+1==len(seen)
 return dict(order=order,ranks=ranks,n=len(seen))
def prep(a,tag):
 t=a['t'];assert 0<len(t)<=24576
 val=answer(a['x'],t,ds)
 o=None
 if a['blob']:
    try:o=parse_order(a['blob'],t)
    except Exception:problem(tag+'_order')
 seq=Counter(zip(t,t[1:],t[2:],t[3:],t[4:]))
 s=dict(case=case,tag=tag,source=a['file'],json_sha=a['raw'],trace_sha=sha(a['blob']) if a['blob'] else None,output_length=len(t),recorded=o['n'] if o else 0,answer_sha=sha(val.encode()) if val else None)
 inventory.append(s)
 paths.write(enc(dict(s,tokens=t,answer=val,order=o['order'] if o else None))+'\n')
 return dict(t=t,ans=val,order=o,grams=seq)
def compare(a,b,label):
 x=a['t'];y=b['t'];n=min(len(x),len(y))
 lcp=next((k for k in range(n) if x[k]!=y[k]),n)
 den=max(len(x)-4,0)+max(len(y)-4,0)
 d=dict(case=case,ds=ds,id=i,comparison=label,lcp=lcp,lcp_frac=lcp/max(len(x),len(y)),identical=int(x==y),dice5=2*sum((a['grams']&b['grams']).values())/den if den else None,answer_equal=int(a['ans']==b['ans']) if a['ans'] and b['ans'] else None)
 A=a['order'];C=b['order']
 if A and C:
    s=p=0;reason='same' if A['n']==C['n']==len(x)==len(y) else 'length_or_censor'
    for k,(u,v) in enumerate(zip(A['order'],C['order'])):
        if u!=v:reason='position';break
        p+=len(u)
        if any(x[j]!=y[j] for j in u):reason='token';break
        s+=len(u)
    if reason in ('position','token'):
        d.update(split_pass=k+1,left_positions=enc(u),right_positions=enc(v),left_tokens=enc([x[j] for j in u]),right_tokens=enc([y[j] for j in v]))
    cut=min(A['n'],C['n'])
    if reason=='length_or_censor' and cut<n:
        reason='censored';s=p=None
    order_only=0
    for u,v in zip(A['order'],C['order']):
        if u!=v:break
        order_only+=len(u)
    if cut<n and order_only==cut:order_only=None
    d.update(shared_commits=s,position_lcp=order_only,stop=reason)
    if cut>=512:
        m=rvs=allp=0
        for j in range(512):
            ba,ra=A['ranks'][j];bb,rb=C['ranks'][j]
            if ba!=bb:break
            for z in range(j+1,min(512,ba+32)):
                da=ra-A['ranks'][z][1];db=rb-C['ranks'][z][1]
                allp+=1;m+=int((da==db==0) or da*db>0);rvs+=int(da*db<0)
        else:
            if allp:d.update(order512=m/allp,reversed512=rvs/allp)
 comparisons.append(d);return d
fields=['shared_commits','position_lcp','lcp','lcp_frac','dice5','identical','answer_equal','order512','reversed512']
with gzip.open(O/'retained_paths.jsonl.gz','wt',encoding='utf8') as paths,(O/'checkpoint.jsonl').open('w') as ck:
 for num,r in enumerate(selected,1):
    ds,i=key(r);case=ds+'_'+i;obj={};out=dict(case=case,ds=ds,id=i,bf=r['bf'],q0=r['q0'],k0=r['k0'],q1=r['q1'],k1=r['k1'])
    for p,m in [('Q',Q),('K',K)]:
        for ar,c in [('native','0'),('h17','1')]:
            tag=p+c;v=branches[ds,i,m,ar]
            assert int(v['after_D'])==r[tag.lower()]
            out[tag+'_via']=v['evidence']
            try:
                a=readbase(r,m,ar)
                obj[tag]=prep(a,tag)
            except Exception:problem(tag);continue
            if not v.get('D_trace'):obj[tag+'D']=obj[tag]
            else:
                try:obj[tag+'D']=prep(readD(a),tag+'D')
                except Exception:problem(tag+'D')
    try:
        b=readbf(r)
        if b:obj['BF']=prep(b,'BF')
    except Exception:problem('BF')
    refs={'QK':('Q','K'),'Q_BF':('Q','BF'),'K_BF':('K','BF')}
    cache={}
    for suf,title in [('D','rewind'),('','plain')]:
        for label,(left,right) in refs.items():
            results=[]
            for c in ('0','1'):
                l=left+c+suf;h=right+c+suf if right!='BF' else right
                if l not in obj or h not in obj:break
                name=title+'_'+label+'_'+c
                val=compare(obj[l],obj[h],name);results.append(val)
                cache[l,h]=val
            if len(results)==2:
                for f in fields:
                    before,after=[d.get(f) for d in results]
                    if None not in (before,after):out[title+'_'+label+'_'+f]=after-before
        for l,h in [('Q1','K0'),('K1','Q0'),('Q0','Q1'),('K0','K1')]:
            if l+suf in obj and h+suf in obj:
                val=compare(obj[l+suf],obj[h+suf],title+'_'+l+'_'+h)
                if (l,h) in [('Q1','K0'),('K1','Q0')] and ('Q0'+suf,'K0'+suf) in cache:
                    for f in fields:
                        a=cache['Q0'+suf,'K0'+suf].get(f);b=val.get(f)
                        if None not in (a,b):out[title+'_'+l+'_'+h+'_'+f]=b-a
    if 'rewind_QK_shared_commits' not in out:gaps.append(dict(case=case,reason='missing or censored',available=enc({k:(v['order']['n'] if v['order'] else 0) for k,v in obj.items()})))
    wide.append(out);ck.write(enc(out)+'\n');ck.flush()
    if num%5==0 or num==77:print('Checked',num,'/77 missing order',len(gaps),'issues',len(issues))
save('paths',inventory);save('comparisons',comparisons);save('changes',wide);save('missing_order',gaps);save('errors',issues)
for e in issues[:3]:print(e)
rng=np.random.default_rng(20261225);stats=[]
lookup={(t['case'],t['comparison']):t for t in comparisons}
for name,v in sets(wide):
 for f in sorted(set().union(*(r.keys() for r in v))-set(['case','ds','id','bf','q0','q1','k0','k1'])):
    if f.endswith('_via'):continue
    g=[r for r in v if f in r];t=[r[f] for r in g];n=len(t)
    z=np.zeros(20000)
    for sub in sorted({r['ds'] for r in g}):
        a=np.array([r[f] for r in g if r['ds']==sub])
        z+=rng.choice(a,(len(z),len(a))).sum(1)
    lo,hi=np.percentile(z/n,[2.5,97.5])
    w=sum(x>0 for x in t);l=sum(x<0 for x in t)
    s=dict(dataset=name,metric=f,n=n,mean_delta=float(np.mean(t)),median_delta=float(np.median(t)),increase=w,decrease=l,ties=n-w-l,lo=float(lo),hi=float(hi),sign_p=exact(w,l))
    title,tag,field=f.split('_',2)
    if tag=='QK':
        for c,label in [('0','before'),('1','after')]:
            values=[lookup[r['case'],title+'_QK_'+c][field] for r in g]
            s[label+'_mean']=float(np.mean(values));s[label+'_median']=float(np.median(values))
    stats.append(s)
    if (name=='All' and ('_QK_' in f or f.endswith(('_dice5','_shared_commits')))) or f=='rewind_QK_shared_commits':
        print(name,f,'n',n,('means %.5g -> %.5g'%(s['before_mean'],s['after_mean'])) if tag=='QK' else '','+/-/=',w,l,n-w-l,'mean %.5g median %.5g CI [%.5g,%.5g] sign p %.5g'%(s['mean_delta'],s['median_delta'],lo,hi,s['sign_p']))
save('summary',stats)
print('Known grade selection, no causal or independent replication claim. Metrics with missing inputs omitted. Position-only after split is descriptive. No GPU or candidate execution.')


