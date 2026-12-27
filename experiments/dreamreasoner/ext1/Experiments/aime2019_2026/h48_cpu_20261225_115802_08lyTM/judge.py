import os,sys,json,hashlib,csv,subprocess as sp,signal,tempfile,math,time,zipfile,shutil,gzip,re,io,base64,zlib,pickletools,traceback
from pathlib import Path
from collections import Counter
O=Path(__file__).resolve().parent
B=Path.cwd()
T=Path('/tmp')/f'evgeniystep-dream-{os.getuid()}-v1'
if T.exists():assert not T.is_symlink() and T.stat().st_uid==os.getuid() and T.stat().st_mode&0o077==0
name='dream_h23_lcb_v6_175_k4v4_24576_v1'
dirs=[x/name for x in (T,B) if (x/name/'protocol.json').is_file()]
assert dirs,'H23 not found'
def sha(b):return hashlib.sha256(b).hexdigest()
def digest(f):
    with f.open('rb') as s:return hashlib.file_digest(s,'sha256').hexdigest()
def read(f):return json.loads(f.read_bytes())
def enc(x):return json.dumps(x,ensure_ascii=True,allow_nan=False)
def put(f,b):
    if isinstance(b,str):b=b.encode()
    t=f.with_suffix(f.suffix+'.tmp');t.write_bytes(b);t.replace(f)
def save(n,rows):
    s=io.StringIO();w=csv.DictWriter(s,fieldnames=list(dict.fromkeys(k for r in rows for k in r)) or ['id'])
    w.writeheader();w.writerows(rows);put(O/(n+'.csv'),s.getvalue())
def loop(t):
 for k in range(1,min(256,len(t)//3)+1):
  n=max(64,3*k)
  if len(t)>=n and t[-n:-k]==t[-n+k:]:return k
 return 0
def run(f,fn,inp):
    start=time.monotonic()
    with tempfile.TemporaryFile(dir=O) as out,tempfile.TemporaryFile(dir=O) as err:
        try:
            p=sp.run([sys.executable,'-I','-S','-B','-X','utf8',str(O/'worker.py'),str(f),fn],cwd='/',input=inp.encode(),stdout=out,stderr=err,timeout=12,env={'LC_ALL':'C.UTF-8','CUDA_VISIBLE_DEVICES':''},close_fds=True)
            rc=p.returncode
        except sp.TimeoutExpired:rc=-999
        err.seek(0);out.seek(0);e=err.read();b=out.read()
    if not e.startswith(b'H48_FILTER_OK\n'):raise RuntimeError(('Isolation failed',rc,e[:600]))
    e=e.split(b'\n',1)[1]
    status={0:'OK',24:'SYNTAX',25:'ENV_REVIEW',26:'MEMORY',-999:'TIMEOUT',-signal.SIGKILL:'CPU_OR_KILL',-signal.SIGXCPU:'TIMEOUT',-signal.SIGXFSZ:'OUTPUT_LIMIT'}.get(rc,'RUNTIME')
    return dict(status=status,rc=rc,elapsed=round(time.monotonic()-start,5),stdout=b.decode('utf8','replace'),stderr=e.decode('utf8','replace'))
def smoke():
    checks=[]
    for src,fn,inp,expected in [('print(int(input())+2)','','3\n','5'),('class Solution:\n def add(self,x: List[int]):return sum(x)','add','[1,2]\n','3'),("open('/etc/passwd')",'','','ENV_REVIEW'),('import socket; socket.socket()','','','ENV_REVIEW'),('import os; os.fork()','','','ENV_REVIEW'),('x=','','','SYNTAX')]:
        f=O/'probe.txt';put(f,src);v=run(f,fn,inp);checks.append(v)
        assert v['status']==expected or (v['status']=='OK' and v['stdout'].strip()==expected),v
    put(O/'isolation.json',enc(checks))
    print('Sandbox OK: stdin, Solution, denied open/socket/fork, syntax')
def same(a,b):
    if type(a)==list and type(b)==list:return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    if type(a) in (float,int) and type(b) in (float,int) and float in (type(a),type(b)):
        return math.isclose(a,b,abs_tol=1e-6,rel_tol=1e-6)
    return type(a)==type(b) and a==b
def compare(ans,ref,fn):
    try:
        if fn:return same(json.loads(ans),json.loads(ref))
        return [s.strip() for s in ans.strip().splitlines()]==[s.strip() for s in ref.strip().splitlines()]
    except (ValueError,TypeError,OverflowError,RecursionError):return False
def tests(x):
    ops=list(pickletools.genops(zlib.decompress(base64.b64decode(x['private_test_cases']))))
    assert all(o.name in ('PROTO','FRAME','BINUNICODE','SHORT_BINUNICODE','MEMOIZE','STOP') for o,_,_ in ops)
    s,=[v for o,v,_ in ops if o.name.endswith('UNICODE')]
    return [(kind,t) for kind,l in [('public',json.loads(x['public_test_cases'])),('private',json.loads(s))] for t in l]
def exact(w,l):
    n=w+l
    return min(1.,2*sum(math.comb(n,i) for i in range(min(w,l)+1))/2**n)
M=['qumix_k4v4','dllm_kvq_k4v4']
arms=['bf16']+[m+'_'+a for m in M for a in ('control','h17')]
def report(rows):
    save('per_id',rows)
    summary=[];pairs=[];changes=[]
    for lev in ['all','easy','medium','hard']:
        g=[r for r in rows if lev=='all' or r['difficulty']==lev]
        for a in arms+[m+'_h21' for m in M]:
            v=[r for r in g if r['arm']==a]
            if not v:continue
            u=[r for r in v if r['ok']!=None]
            summary.append(dict(level=lev,arm=a,n=len(v),graded=len(u),passed=sum(r['ok'] for r in u),review=len(v)-len(u),pct=round(100*sum(r['ok'] for r in u)/len(u),3) if u else None,loops=sum(bool(r['period']) for r in v),**Counter(r['status'] for r in v)))
        index={(r['id'],r['arm']):r for r in g if r['ok']!=None}
        for m in M:
            for a,b in [('bf16',m+'_control'),(m+'_control',m+'_h17'),(m+'_control',m+'_h21'),(m+'_h17',m+'_h21')]:
                ids=[i for i in range(1,176) if (i,a) in index and (i,b) in index]
                if not ids:continue
                delta=[index[i,b]['ok']-index[i,a]['ok'] for i in ids]
                w=delta.count(1);l=delta.count(-1)
                pairs.append(dict(level=lev,before=a,after=b,n=len(ids),wins=w,losses=l,delta_pp=round(100*(w-l)/len(ids),3),p=exact(w,l)))
                if lev=='all':changes.extend(dict(id=i,before=a,after=b,change=t) for i,t in zip(ids,delta) if t)
    pr=sorted([x for x in pairs if x['level']=='all' and x['after'].endswith('_h17')],key=lambda x:x['p'])
    z=0
    for j,x in enumerate(pr):z=max(z,min(1.,(2-j)*x['p']));x['holm2']=z
    save('summary',summary);save('paired',pairs);save('changes',changes)
    msg='\n'.join(enc(x) for x in summary+pairs if x['level']=='all')
    put(O/'report.txt','H48 preliminary, one saved generation per arm; H21 routed. Not official scores.\n'+msg+'\n')
def main():
    print('H48 CPU',time.ctime(),dirs)
    smoke()
    D=dirs[0];sig=digest(D/'protocol.json')
    assert all(digest(d/'protocol.json')==sig for d in dirs)
    plan=read(D/'plan.json');assert len(plan)==175 and digest(D/'plan.json')==read(D/'protocol.json')['sha']['plan.json']
    for n in ('plan.json','protocol.json'):shutil.copyfile(D/n,O/n)
    src=next((d/'test6.jsonl' for d in dirs+[B/'dream_h23_lcb30_k4v4_24576_v1'] if (d/'test6.jsonl').is_file() and digest(d/'test6.jsonl')=='bb4c364f71921c4495a6ad15abe1a927350b720009f4933e2e71f8af0f6fd1f5'),None)
    assert src,'Missing verified test6.jsonl'
    suite={};total=0;format_errors={}
    with src.open('rb') as data:
        for line in data:
            x=json.loads(line);q=x['question_id'];assert q not in suite
            suite[q]=x;ts=tests(x);total+=len(ts)
            if x['starter_code']:
                for _,t in ts:
                    try:json.loads(t['output'])
                    except ValueError:format_errors[q]='functional output format'
                    for s in t['input'].splitlines():
                        if s.strip():
                            try:json.loads(s)
                            except ValueError:format_errors[q]='functional input format'
    put(O/'test_format_review.json',enc(format_errors))
    assert total==7000 and len(suite)==175
    put(O/'design.json',enc(dict(protocol=sig,source=str(src),test_sha=digest(src),tests=total,python=sys.version,limits='6 CPU s, 12 wall s, 1 GiB AS, 4 MiB each output per test',comparison='stdin stripped lines; Solution JSON numeric float tolerance 1e-6; last closed Python fence after think; fail fast; ENV and ambiguous kills excluded',primary='H17 vs control two-sided exact McNemar, Holm 2, exploratory',isolation='new uid-preserving unprivileged process per test, -I -S, seccomp syscall allow list, no open/socket/fork/exec, no test answers sent')))
    routes={}
    for ix,d in enumerate(dirs):
        f=d/'h21_routes.csv'
        if not f.exists():continue
        g=O/f'routes_{ix}.csv';shutil.copyfile(f,g)
        for r in csv.DictReader(g.read_text(encoding='utf-8-sig').splitlines()):
            k=int(r['id']),r['mode'];assert r['selected'] in (k[1]+'_control',k[1]+'_h17')
            assert routes.setdefault(k,r['selected'])==r['selected']
    jobs=[];bad=[];pending=[]
    for i in range(1,176):
        p=plan[str(i)];q=p['question_id'];x=suite[q]
        assert all(p[k]==x[k] for k in ('starter_code','question_content','difficulty','platform'))
        for a in arms:
            files=[d/f'{i}_{a}.json' for d in dirs if (d/f'{i}_{a}.json').is_file()]
            if not files:pending.append(dict(id=i,arm=a));continue
            try:
                f=files[0];v=read(f);t=v['token_ids']
                assert v['sig']==sig and v['id']==i and v['arm']==a and len(t)==v['length']<=24576
                assert all(digest(z)==digest(f) for z in files[1:])
                assert digest(f.with_suffix('.jsonl.gz'))==v['trace_sha']
                txt=v['raw_text'];unfinished='<think>' in p['prompt']+txt and '</think>' not in txt
                final=txt.rsplit('</think>',1)[-1] if not unfinished else ''
                blocks=re.findall(r'(?ims)^[ \t]*\x60{3}[ \t]*(?:python3?|py)?[ \t]*\r?\n(.*?)^[ \t]*\x60{3}',final)
                code=blocks[-1].strip() if blocks else ''
                path=O/'code'/(f.stem+'.txt');put(path,code)
                jobs.append(dict(id=i,arm=a,question=q,platform=p['platform'],difficulty=p['difficulty'],source=str(f),sha=digest(f),trace_sha=v['trace_sha'],length=len(t),period=loop(t),unfinished=int(unfinished),code=path.name,code_sha=digest(path),swaps=v['changed'],checks=v['checks'],nfe=v['nfe']))
            except Exception:bad.append(dict(id=i,arm=a,error=traceback.format_exc()))
    save('inventory',jobs);save('invalid',bad);save('pending',pending)
    print('Verified',len(jobs),'pending',len(pending),'invalid',len(bad),'tests',total)
    assert jobs
    rows=[];cache={};last=None
    with (O/'checkpoint.jsonl').open('w') as stream:
        for j,r in enumerate(jobs,1):
            if last!=r['id']:
                last=r['id'];x=suite[r['question']];ts=tests(x)
                fn=re.search(r'def\s+(\w+)\s*\(',x['starter_code']).group(1) if x['starter_code'] else ''
            key=last,r['code_sha'],r['unfinished']
            f=O/'code'/r['code']
            if key not in cache:
                log=f.stem+'.jsonl.gz';passed=attempted=0
                state='UNFINISHED' if r['unfinished'] else 'NO_CODE'
                with gzip.open(O/'tests'/log,'wt',encoding='ascii') as z:
                    if r['question'] in format_errors:state='ENV_REVIEW'
                    elif f.stat().st_size:
                        for idx,(kind,t) in enumerate(ts):
                            assert t['testtype']==('functional' if fn else 'stdin')
                            v=run(f,fn,t['input']);attempted+=1;state=v['status']
                            if state=='OK':state='PASS' if compare(v['stdout'],t['output'],fn) else 'WRONG'
                            z.write(enc(dict(index=idx,kind=kind,verdict=state,input_sha=sha(t['input'].encode()),expected_sha=sha(t['output'].encode()),**v))+'\n')
                            if state!='PASS':break
                            passed+=1
                cache[key]=dict(status=state,ok=None if state in ('ENV_REVIEW','CPU_OR_KILL') else int(state=='PASS' and passed==len(ts)),passed=passed,attempted=attempted,total=len(ts),test_log=log)
            row=dict(r,**cache[key]);rows.append(row)
            if any(routes.get((last,m))==r['arm'] for m in M):
                rows.append(dict(row,arm=r['arm'].rsplit('_',1)[0]+'_h21',selected=r['arm']))
            stream.write(enc(row)+'\n');stream.flush()
            if j%10==0 or j==len(jobs):
                report(rows);print(time.ctime(),'Checked',j,'/',len(jobs),'unique',len(cache),'last',last,row['status'],flush=True)
    print((O/'report.txt').read_text())
if __name__=='__main__':
    try:main()
    except BaseException:
        put(O/'failure.txt',traceback.format_exc());raise
    finally:
        files=sorted(f for f in O.rglob('*') if f.is_file() and f.name!='runner.log')
        m=O/'SHA256.txt';put(m,''.join(digest(f)+'  '+f.relative_to(O).as_posix()+'\n' for f in files))
        a=O.with_suffix('.zip')
        with zipfile.ZipFile(a,'x',zipfile.ZIP_DEFLATED) as z:
            for f in files+[m]:z.write(f,f.relative_to(O).as_posix())
        with zipfile.ZipFile(a) as z:assert z.testzip() is None
        h=digest(a);put(Path(str(a)+'.sha256'),h+'  '+a.name+'\n')
        if not (O/'failure.txt').exists():put(O/'FINISHED',h+'\n')
        print('ZIP OK',a,h)
