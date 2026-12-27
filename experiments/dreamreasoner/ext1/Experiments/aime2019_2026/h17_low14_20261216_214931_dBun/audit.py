import csv,json,gzip,hashlib,sys
from collections import Counter
from itertools import zip_longest
from pathlib import Path
O=Path(__file__).resolve().parent
H=Path('dream_h17_recent32_margin01_v1')
L=Path('dream_h12_h13_swaps_v1')
C=Path('dream_aime90_bf_rank_k4v4_v1')
cases={'qumix_k4v4':([69,89,2013,2047],[2041,2046]),
       'dllm_kvq_k4v4':([73,82,2023,2031],[71,79,89,2038])}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def diff(a,b):return next((i for i,(u,v) in enumerate(zip_longest(a,b)) if u!=v),-1)
def save(name,rows):
    if rows:
        with (O/name).open('w',newline='',encoding='utf-8-sig') as f:
            w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
try:
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(str(Path.home()/'.cache/huggingface/hub/models--Dream-org--DreamReasoner-8B/snapshots/ed62b1d2c82ccd234b05ed2463b4c0ee640f2068/tokenizer.json'))
    def dec(a):return tok.decode(a,skip_special_tokens=False)
except Exception as err:
    print('Token IDs only',err)
    def dec(a):return str(a)
def context(a,j):
    if j<0:return ''
    return dec(a[max(0,j-40):j])+'⟦'+dec(a[j:j+1])+'⟧'+dec(a[j+1:j+60])
def trace(f,low):
    x=read(f);p=f.with_suffix('.jsonl.gz')
    assert sha(p)==x['trace_sha'],p
    fixed={};cur={};states={};hist=hashlib.sha256()
    prev=None;sw=eligible=calls=0
    with gzip.open(p) as stream:
        for line in stream:
            t=json.loads(line)
            if low:
                b,s,q,bf,ch,h,ts,ps,bt,bp=t
                local=None
            else:
                b,s,q,ch,h,ts,ps=[t[k] for k in ('block','step','q','chosen','hidden','tokens','probs')]
                bp=t.get('local_probs');local=t.get('local')
            if b!=prev:
                if prev!=None:
                    assert b>prev
                    hist.update(json.dumps(sorted(cur.items())).encode())
                cur={};prev=b
            key=(b,tuple(h),tuple(sorted(cur.items())),hist.digest())
            assert key not in states
            top=max(ps);gap=top-sorted(ps)[-2] if len(h)>1 else 1
            ok=len(q)==1 and len(h)>1 and top<.9
            eligible+=ok
            if low:
                coin=hashlib.sha256(f"h1213v1/0/{x['id']}/{x['mode']}/{eligible}".encode()).digest()[0]<128
                reason='cap4' if sw>=4 else 'sample_skip' if not coin else 'BF_keeps_Q'
                assert (bp!=None)==(ok and sw<4 and top<=.6 and coin)
            else:
                assert (bp!=None)==(ok and b>=32 and top<=.6 and gap<=.02)
                reason='prefix<32' if b<32 else 'gap>0.02' if gap>.02 else 'local_keeps_Q' if local in q else 'margin<0.01'
            calls+=bp!=None
            margin=sorted(bp)[-1]-sorted(bp)[-2] if bp!=None else None
            states[key]=(s,q,ch,ts,ps,reason,margin,local,sw,bp)
            sw+=q!=ch
            for k in ch:
                assert b+k not in fixed
                cur[b+k]=fixed[b+k]=ts[h.index(k)]
    assert all(fixed.get(j)==u for j,u in enumerate(x['token_ids']))
    assert (calls,sw)==((x['stats']['bf_calls'],x['stats']['changed']) if low else (x['checks'],x['changed']))
    return x,states
rows=[];events=[];errors=[]
def run(m,i,before):
    name=f'{i}_{m}'
    c=read(C/(name+'_control.json'))
    l,A=trace(L/(name+'_low_4_0.json'),True)
    h,B=trace(H/(name+'.json'),False)
    for x in (l,h,c):
        assert x['id']==i and x['mode']==m
    assert l['correct'] and not h['correct'] and c['correct']==before==h['control']
    assert l['gold']==c['gold']==h['gold']
    a,b,d=[x['token_ids'] for x in (l,h,c)]
    j=diff(a,b);common=0;first=None;ev=[]
    for key in dict.fromkeys([*A,*B]):
        u=A.get(key);v=B.get(key)
        ls=u and u[1]!=u[2];hs=v and v[1]!=v[2]
        same=u!=None and v!=None
        common+=same
        if not (ls or hs or (same and (u[1]!=v[1] or u[3]!=v[3] or u[4]!=v[4]))):continue
        off,hidden,_,_=key
        if not same:why='L_unmatched' if u else 'H_unmatched'
        elif u[1]!=v[1] or u[3]!=v[3] or u[4]!=v[4]:why='Q_mismatch'
        elif u[2]==v[2]:why='same_swap'
        elif ls and hs:why='different_winner'
        elif ls:why=v[5]
        else:why=u[5]
        if same and first is None and (u[2]!=v[2] or any(u[3][hidden.index(k)]!=v[3][hidden.index(k)] for k in u[2])):
            first=f'{off}/{u[0]} {why}'
        r=dict(id=i,method=m,group='spoiled' if before else 'missed',block=off,reason=why,
               shared=int(same),first=int(same and first==f'{off}/{u[0]} {why}'),hidden=list(hidden))
        for tag,z,seq in [('L',u,a),('H',v,b)]:
            vals=dict(step=None,swap=None,prior=None,q=None,chosen=None,candidate=None,promoted=None,
                      final=None,gap=None,margin=None,local=None,probs=None,rescore=None,tokens=None,context=None)
            if z:
                s,q,ch,ts,ps,_,margin,local,n,bp=z
                k=off+q[0]
                vals.update(step=s,swap=int(q!=ch),prior=n,q=[off+t for t in q],chosen=[off+t for t in ch],
                    candidate=dec([ts[hidden.index(q[0])]]),promoted=dec([ts[hidden.index(ch[0])]]),
                    final=dec(seq[k:k+1]),gap=max(ps)-sorted(ps)[-2] if len(ps)>1 else None,
                    margin=margin,local=off+local if local!=None else None,probs=ps,rescore=bp,
                    tokens=ts,context=context(seq,k))
            r.update({tag+'_'+k:w for k,w in vals.items()})
        ev.append(r)
    cnt=Counter(r['reason'] for r in ev if r['L_swap'])
    row=dict(id=i,method=m,group='spoiled' if before else 'missed',first=first,shared=common,
             low_passes=len(A),h17_passes=len(B),low_swaps=sum(r['L_swap'] or 0 for r in ev),
             h17_swaps=sum(r['H_swap'] or 0 for r in ev),low_reasons=dict(cnt),
             diff_LH=j,diff_CL=diff(d,a),diff_CH=diff(d,b),C=c['pred'],L=l['pred'],H=h['pred'],
             control_len=len(d),low_len=len(a),h17_len=len(b),low_context=context(a,j),h17_context=context(b,j),
             low_sha=l['trace_sha'],h17_sha=h['trace_sha'])
    print(i,m,row['group'],'first',first,'diff',j,'L/H swaps',row['low_swaps'],row['h17_swaps'],dict(cnt))
    rows.append(row);events.extend(ev)
for m,groups in cases.items():
    for before,ids in enumerate(groups):
        for i in ids:
            try:run(m,i,before)
            except Exception as e:
                import traceback
                errors.append(dict(id=i,method=m,error=traceback.format_exc()))
                print('ERROR',i,m,repr(e))
save('cases.csv',rows);save('events.csv',events);save('errors.csv',errors)
for g in ('missed','spoiled'):
    print(g,'first divergence',Counter(r['reason'] for r in events if r['group']==g and r['first']))
    print(g,'Low swaps',Counter(r['reason'] for r in events if r['group']==g and r['L_swap']))
print('Verified',len(rows),'/14 | errors',len(errors))
