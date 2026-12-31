import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
rx=re.compile(r'(?<![a-zA-Z0-9.,_√±])([1-9]\d{0,6})[ \t]*(\+|-|−|\*|×|\\times|\\cdot)[ \t]*([1-9]\d{0,6})[ \t]*=[ \t]*([1-9]\d{1,8})(?![\d]|[.,]\d)')
def equations(txt):
    for m in rx.finditer(txt):
        x,op,y,val=m.groups()
        op='+' if op=='+' else '-' if op in ['-','−'] else '*'
        x,y,val=map(int,(x,y,val))
        truth={'+':x+y,'-':x-y,'*':x*y}[op]
        if truth<10 or len(str(truth))!=len(str(val)):continue
        if re.search(r'(?:[√±+\-−*/×^.,\d]|\\times|\\cdot|\\div|\\frac|\\sqrt|\\pm|\\binom|\\log|\\mod|\\over|\\approx|\\equiv|\\le|\\ge|\\lt|\\gt|\\leq|\\geq|\\pm|\\choose|\\sum|\\pi|\\sin|\\cos|\\tan|\\left|\\right|\\infty)[ \t]*$',txt[max(0,m.start()-22):m.start()]):continue
        if re.match(r'[ \t]*(?:[μ√±+\-−*/×^_%!]|\\times|\\cdot|\\div|\\sqrt|\\pm|\\pi|\\frac|\\binom|[a-zA-Z]\b|\.{2}|…)',txt[m.end():m.end()+22]):continue
        if re.search(r'(?:not possible|false|impossible|mod\b|≡)',txt[m.end():m.end()+16],re.I):continue
        # Manual exclusions after inspection of the literal equations.
        if (x,op,y,val) in [(2021,'+',1011,1010),(8,'*',1156,2024),(120,'+',120,828)]:continue # modular, refuted hypothesis, implicit 588
        yield m,x,op,y,truth,val

from collections import defaultdict
T=dict(lines(161,'texts'))
meta=read(165,'texts.csv').set_index('digest')
anc=read(161,'anchors.csv').merge(read(161,'index.csv')[['num','digest']],on='num')
links=pd.concat([allrows[['uid','mode',k+'_sha',k+'dig','bl',k+'_start']].set_axis(['uid','mode','sha','digest','bl','stop'],axis=1) for k in 'AB']).drop_duplicates()
links['phase']=links.bl%32
assert links.groupby('digest')['phase'].nunique().max()==1
h2d=links.set_index('sha').digest.to_dict()
X={}
for h,x in lines(160,'sequences'):
    if h in h2d:
        assert hashlib.sha256(js.dumps(x)).hexdigest()==h2d[h]
        X[h2d[h]]=x
assert set(meta.index)==set(X)<=set(T)
steps=dict(lines(161,'schedule'))
for scope in ['native','edits']:
    lookup=read(155,scope+'_catalog.csv').set_index('key').sha.to_dict()
    for key,uid,mode,src0,blocks,_ in lines(155,scope):
        h=lookup[key]
        if h not in h2d or h in steps:continue
        seq=X[h2d[h]]
        step=[]
        for start,x,ts in blocks:
            for j,val in enumerate(x):
                if 0<=start+j<len(seq):
                    assert start+j==len(step) and seq[start+j]==val
                    step.append(ts[j])
        assert len(step)==len(seq)
        steps[h]=step
assert set(h2d)<=set(steps)
snap=defaultdict(list)
for r in raw.itertuples():
    if r.trace in steps:
        snap[r.trace,int(r.n)].append((r.job,r.status))
def hit(h,i):
    if h not in steps or i>=len(steps[h]):return 'no_schedule'
    states=snap[h,steps[h][i]]
    return 'PASS' if any(k=='PASS' for _,k in states) else ('REVIEW' if states else 'absent')
check=[]
for r in anc.itertuples():
    if r.status!='specific':continue
    for st in links[links.digest==r.digest].sha.unique():
        check.append(dict(num=r.num,uid=r.uid,trace=st,mode=r.mode,start=r.start,pos=r.pos,
             begin=hit(st,r.start),end=hit(st,r.pos),any_pass=any(hit(st,i)=='PASS' for i in range(r.start,r.pos+1))))
save(check,'anchor_coverage.csv')
print('anchor coverage',pd.DataFrame(check).groupby('num').any_pass.max().value_counts())
tk=Tokenizer.from_file(str(source(150,'tokenizer.json')))
keep=list(range(33,127))+list(range(161,173))+list(range(174,256))
rem=[i for i in range(256) if i not in keep]
dec=dict(zip(map(chr,keep+list(range(256,256+len(rem)))),keep+rem))
@lru_cache(None)
def bs(i):return bytes(dec[c] for c in tk.id_to_token(i))
def word(i):return bs(i).decode(errors='replace')
choices=[]
for r in f.itertuples():
    a=jobs[r.job]; past=history(a)
    A,B=X[r.Adig],X[r.Bdig]
    assert past==A[:max(0,r.bl)]==B[:max(0,r.bl)]
    assert r.n==steps[r.A_sha][r.bl+r.A]
    d=r.different
    z0=dict(id=r.id,different=d)
    if 0<=d<min(len(A),len(B)):
        assert A[:d]==B[:d] and A[d]!=B[d]
        cutoff=max(0,d-(d-r.bl)%32)
        for k,t,h in [('A',A[d],r.A_sha),('B',B[d],r.B_sha)]:
            z0[k+'_token']=t
            z0[k+'_word']=word(t)
            z0[k+'_past']=A[:cutoff].count(t)
            z0[k+'_fork']=past.count(t)
            z0[k+'_coverage']=hit(h,d)
            z0[k+'_reveal']=steps[h][d]
    for k,j in [('L',r.L),('R',r.R)]:
        t=forecast(a,j)
        z0[k+'_forecast']=word(t)
        z0[k+'_prior_n']=past.count(t)
    choices.append(z0)
save(f.merge(pd.DataFrame(choices),on=['id','different']),'forks.csv.gz')
# Fixed, completed blocks only; prompt excluded. Numeric spans are strings of digits.
rows=[]
for r in links.sort_values('stop').drop_duplicates('digest').itertuples():
    g=r.digest
    txt=T[g];ids=X[g]
    eq=list(equations(txt))
    if not eq:continue
    vals=[bs(i) for i in ids]
    assert b''.join(vals).decode(errors='replace')==txt
    ends=np.cumsum([len(x) for x in vals])
    data=b''.join(vals)
    # Locate ASCII spans directly on the byte stream even if decoding inserted U+FFFD.
    if data!=txt.encode():
        import codecs
        decoder=codecs.getincrementaldecoder('utf8')('replace')
        emitted=[decoder.decode(bytes([ch])) for ch in data]+[decoder.decode(b'',True)]
        assert ''.join(emitted)==txt
        char_ends=np.cumsum([len(x) for x in emitted])
    def tok(c):
        b0=len(txt[:c].encode()) if data==txt.encode() else char_ends.searchsorted(c,side='right')
        return int(ends.searchsorted(b0,side='right'))
    # Digit ids are single ASCII tokens. Enumerate historical integer strings once.
    hist=defaultdict(list)
    for m in re.finditer(rb'[0-9]{2,}',b''.join(vals)):
        hist[m[0].decode()].append(int(ends.searchsorted(m.end()-1,side='right')))
    for m,x,op,y,truth,val in eq:
        i=tok(m.start(4));k=tok(m.start())
        if i+len(str(val))>min(meta.at[g,'draft'],r.stop):continue
        assert ids[i:i+len(str(val))]==[15+int(t) for t in str(val)],(g,i,m[0],ids[i:i+8])
        b=max(0,k-(k-r.bl)%32)
        diff=[j for j,(p,q) in enumerate(zip(str(val),str(truth))) if p!=q]
        key=f'{x}{op}{y}'
        row=dict(uid=r.uid,mode=r.mode,bench=r.uid.split('/')[0],digest=g,eq=key,truth=truth,val=val,
                 err=int(val!=truth),ndiff=len(diff),start=k,result=i,cut=b,ctx=txt[max(0,m.start()-64):m.end()+55])
        for name,val0 in [('got',val),('true',truth)]:
            hits=[t for t in hist[str(val0)] if t<b-1]
            row[name+'_n']=len(hits)
            row[name+'_gap']=i-max(hits) if hits else None
            if len(diff)==1:
                t=15+int(str(val0)[diff[0]])
                row[name+'_digit']=t-15
                row[name+'_freq']=ids[:b].count(t)
        row['order']=' '.join(str(v) for v in steps[r.sha][k:i+len(str(val))]) if r.sha in steps else ''
        row['sha']=r.sha
        inds=[j for j in range(k,i) if 15<=ids[j]<=24]
        assert ''.join(str(ids[j]-15) for j in inds)==str(x)+str(y)
        row['operands']=' '.join(str(steps[r.sha][j]) for j in inds)
        row['rhs']=' '.join(str(steps[r.sha][j]) for j in range(i,i+len(str(val))))
        row['rhs_counts']=' '.join(str(ids[:b].count(15+int(t))) for t in str(val))
        row['lhs_x']=x;row['lhs_y']=y;row['op']=op
        if diff:
            j=diff[0]; candidate=str(val)
            wrongvals=[candidate[:j]+str(t)+candidate[j+1:] for t in range(int(j==0),10)]
            row['other_hits']=np.mean([any(n<b-1 for n in hist[v]) for v in wrongvals if v not in (str(val),str(truth))])
        if diff:
            j=i+diff[0]
            row['at']=j
            row['coverage']=' '.join(sorted(set(hit(h,j) for h in links[links.digest==g].sha)))
            for h in links[links.digest==g].sha:
                if hit(h,j)=='PASS':
                    for job,status in snap[h,steps[h][j]]:
                        if status!='PASS':continue
                        a=jobs[job]; pos=j-a['position_start']+a['true_prompt_length']
                        assert pos in a['hidden']
                        row['job']=job;row['query']=pos;row['forecast']=forecast(a,pos)-15
                        row['past_span_n']=len(history(a))
        rows.append(row)
ar=pd.DataFrame(rows)
ar['first']=~ar.duplicated(['digest','eq'])
save(ar,'arithmetic.csv.gz')
save(ar[ar.err==1],'candidate_errors.csv')
print(ar.groupby('bench').err.agg(['size','sum']),ar[ar.err==1].coverage.value_counts())
save_refs('inputs.json')
