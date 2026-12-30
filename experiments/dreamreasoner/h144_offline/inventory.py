"""H144 input readers. Imports the existing read-only H104 iterator."""
import os,sys,io,csv,gzip,zipfile,hashlib
from pathlib import Path
import orjson as js
from tokenizers import Tokenizer
from collections import defaultdict, Counter
D=Path(__file__).resolve().parent
R=D.parent
sys.path.insert(0,str(R/'h104_offline'))
from reader import jobs,P,Z,U,sha
def lines(data):return map(js.loads,gzip.decompress(data).splitlines())
def records(b):return list(csv.DictReader(io.StringIO(b.decode('utf-8-sig'))))
def save(name,rows):
    with (D/name).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
def hashed(f):
    with f.open('rb') as fp:return hashlib.file_digest(fp,'sha256').hexdigest()
tfile=R/'h100_offline/tokenizer.json'
assert hashed(tfile)=='b2f85729378b484c6e835481e4a21c887aa3e53139070d5efea962c2f9ab2866'
tok=Tokenizer.from_file(str(tfile))
MASK=tok.token_to_id('<|MASK|>')
assert MASK==151669 and __debug__
table=R/'h123_offline/input/traces.csv'
assert hashed(table)=='e10041fe0d094534cd302ed0559f7765e706664064f47654ef160224fd338e22'
iv={r['key']:r for r in records(table.read_bytes())}
z=zipfile.ZipFile(P/'h115_full.zip')
man=js.loads(z.read('manifest.json'))
def checked(k):
    b=z.read(k);assert sha(b)==man[k],k
    return b
plan=js.loads(checked('plan.json'));rt=js.loads(checked('runtime.json'))
J=plan['jobs']
assert plan['revision']==rt['revision'] and rt['sha']==plan['package']
z82=zipfile.ZipFile(Z)
base='dream_h82a_fullbf_order_4layers_24576_v1/'
proto82=js.loads(z82.read(base+'protocol.json'))
proto64=js.loads((U/'protocol.json').read_bytes())
assert proto82['revision']==proto64['revision']==rt['revision']
assert proto82['calibration']==proto64['cal']
prompts=defaultdict(set)
specific={}
def register(key,text):
    if key not in iv:return
    if key in specific:assert specific[key]==text
    specific[key]=text
    prompts[iv[key]['uid']].add(text)
for tag,j in J.items():register('115:'+tag,j['prompt'])
texts=js.loads(z82.read(base+'prompts.json'))
for j in js.loads(z82.read(base+'plan.json')):
    text=texts[j['uid']];assert sha(text.encode())==j['prompt_sha256']
    register(j['key'],text)
t64=js.loads((U/'prompts.json').read_bytes())
for k,r in iv.items():
    i=r['uid'].split('/')[-1]
    if r['uid'].startswith('train/') and i in t64:register(k,t64[i])
z123=zipfile.ZipFile(P/'h123a.zip')
for row in records(z123.read('per_id.csv')):
    k='123a:'+row['fid']+'_'+row['arm']
    iv[k]=dict(key=k,uid=row['uid'],mode='K' if row['mode'].startswith('dllm') else 'Q',
         platform='H200',src='H123A',complete=int(row['eos']=='True'),length=row['length'],
         sha=row['trace_sha'],steps=row['passes'],path='')
for zipobj,pref in [(zipfile.ZipFile(P/'h94.zip'),''),(z123,'123a:')]:
    p=js.loads(zipobj.read('prompts.json'))
    for job in js.loads(zipobj.read('plan.json'))['plan']:
        for arm in 'ABCE':register(pref+job['fid']+'_'+arm,p[job['key']])
def prompt(key):
    r=iv[key];uid=r['uid'];texts=prompts[uid]
    text=specific.get(key)
    src='own'
    if text is None:
        if len(texts)!=1:return [],'unknown',''
        src='uid_only';text=next(iter(texts))
    ph=sha(text.encode())
    if r['src']=='H35':
        job=js.loads((next(P.glob('dream_h35_bf*'))/(key+'.json')).read_bytes())['job']
        if job['prompt_sha']!=ph:return [],'mismatch',ph
        src='prompt_hash'
    ids=tok.encode(text,add_special_tokens=False).ids
    if key.startswith('115:') and key[4:] in rt['prompts']:
        assert rt['prompts'][key[4:]]==ids,key
        src='runtime'
    assert MASK not in ids
    return ids,src,ph
def rawstream(want=None):
    seen=set()
    def need(k):return k in iv and k not in seen and (want is None or k in want)
    for tag in J:
        key='115:'+tag
        if need(key):yield key,checked('source/'+tag+'.jsonl.gz')
    if want is None or any(k.startswith('123a:') for k in want):
        for k in iv:
            if k.startswith('123a:') and need(k):yield k,z123.read('results/'+k[5:]+'/trace.jsonl.gz')
    for src in ['H82','H35','H64','Legacy']:
        if want and all(iv[k]['src']!=src and not(src=='Legacy' and iv[k]['src'] in ['Native','H31','Rank']) for k in want):continue
        for _,_,_,k,raw,_,_ in jobs(src):
            if need(k) and sha(raw)==iv[k]['sha']:
                seen.add(k);yield k,raw
    for name in ['h82','h84']:
        with zipfile.ZipFile(R/'h106_offline'/(name+'_extra.zip')) as f:
            for n in f.namelist():
                k=('84@' if name=='h84' else '')+n.split('/')[0]
                if n.endswith('/trace.jsonl.gz') and need(k):yield k,f.read(n)
    for src,path,prefix in [('H94',P/'h94.zip','results/'),('H104',R/'h106_offline/h104_snapshot.zip','')]:
        with zipfile.ZipFile(path) as f:
            for k,r in iv.items():
                if r['src']==src and need(k):yield k,f.read(prefix+k+'/trace.jsonl.gz')
def unpack(a):
    if isinstance(a,list):
        b,s,q,_,c,h,t,p=a[:8];w=None;bt,bp=a[8:10] if len(a)>=10 else (None,None)
    else:
        b,s,q,c,h,t,p=(a[k] for k in ('block','step','q','chosen','hidden','tokens','probs'))
        w=a.get('written',a.get('committed_tokens'));bt=a.get('bf_tokens');bp=a.get('bf_probs')
    if w is None:w=[t[h.index(i)] for i in c]
    return b,s,q,c,h,t,p,w,bt,bp
if __name__=='__main__':
    print(len(iv),len(J),len(rt['prompts']),Counter((iv[k]['src'],prompt(k)[1]) for k in iv))
