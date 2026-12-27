import sys,random,zipfile
from pathlib import Path

rank=Path(sys.argv[1]).parent/'dream_aime90_bf_rank_k4v4_v1'
head,sep,_=(rank/'rank.py').read_text().partition('if sys.argv[3]=="check":')
assert sep
exec(compile(head,str(rank/'rank.py'),'exec'))

cases=[
 (2050,0,575,595),(2050,1,447,475),(2038,0,2885,2898),
 (2028,1,1591,1617),(2041,0,902,931),(2041,1,1574,1584),
 (85,0,5642,5665),(2012,1,2033,2057),(2019,1,1756,1772),
 (2022,1,10745,10770),(2043,0,12377,12378),(2045,1,2157,2175),
 (2060,0,14432,14461),(2061,0,11923,11939),(2063,0,16054,16074)
]

def capture(take,args,check,start,step,n,run):
    s=start-n
    h=p.ids_where(args[1])
    q=p.ids_where(take)
    ids=args[2][0,h].tolist()
    prob=args[3][0,h].tolist()

    if s==run['target']:
        run['changed']=1
        run['calls']+=1

    if not run['changed']:
        u,t,orig,_,chosen,hidden,tokens,pr,_,_=json.loads(next(trace))
        assert (s,step+1,q,h,ids,prob)==(u,t,chosen,hidden,tokens,pr)

    for j in q:
        run['tokens_by_pos'][s+j]=ids[h.index(j)]

    if run['error_block']-256<=s<=run['error_block']+32:
        run['steps'].append([s,step+1,q,h,ids,prob])

    return take

marker='        latest=check_bf\n        return result'
assert source.count(marker)==1

code=source.replace(marker,'''        if start-n==branch["target"]:
            if step==0:
                assert block[0].tolist()==branch["initial"]
            return native(block,**dict(kw,past_key_values=mirror))
        return result''')

scope['record']=capture
exec(compile(code,'h4_replay.py','exec'),scope)
(out/'h4_replay.py').write_text(code)

jobs=[]

for i,m,s,pos in cases:
    mode=modes[m]
    c,item,prompt,path=inputs(i,mode)
    stem=f'{i}_{mode}'
    f=rank/(stem+'_control.json')
    ref=p.read(f)
    tr=f.with_suffix('.jsonl.gz')

    assert ref['token_ids']==item['token_ids']
    assert s<=pos<s+32

    lag=random.Random(20261212+i).randint(2,8)

    targets=dict(
        control=-999999,
        local=s,
        early1=s-32,
        random=s-32*lag
    )

    blocks={}
    with gzip.open(tr,'rt') as stream:
        for line in stream:
            u,t,q,_,ch,h,a,pr,_,_=json.loads(line)
            if t==1:
                blocks[u]=h

    assert all(
        blocks[u]==list(range(32))
        for u in list(targets.values())[1:]
    )

    sig2=p.digest(
        (key(path,prompt,c)+p.digest(tr.read_bytes())+code).encode()
    )

    for arm,target in targets.items():
        dest=out/f'{stem}_{arm}.json'

        if dest.exists():
            prev=p.read(dest)
            assert prev['signature']==sig2
            assert prev['target']==target
        else:
            jobs.append((
                i,m,s,pos,arm,target,dest,tr,sig2,
                ref['correct'],ref['pred']
            ))

print('Checked',60-len(jobs),'/60 | remaining',len(jobs))

if sys.argv[3]=='preflight':
    sys.exit()

if jobs:
    model=p.AutoModelForCausalLM.from_pretrained(
        p.MODEL,dtype=torch.bfloat16,**conf
    ).cuda().eval()

    gen=importlib.import_module(
        type(model).__module__.rsplit('.',1)[0]+'.generation_utils'
    )

    qm,params,sha=p.load_qumix()
    assert sha==cal

for i,m,s,pos,arm,target,dest,tr,signature,correct,pred in jobs:
    print('Starting',dest.stem,'block',target,flush=True)

    c,item,prompt,path=inputs(i,modes[m])

    run=dict(
        name=arm,
        start=-1,
        step=-1,
        changed=0,
        target=target,
        error_block=s,
        initial=[model.config.mask_token_id]*32,
        calls=0,
        tokens_by_pos={},
        steps=[]
    )

    with gzip.open(tr,'rt') as trace:
        _,_,r=scope['replay'](
            model,tok,gen,c,policy['policy'],
            qm,params,(item,prompt),branch=run
        )

        if arm=='control':
            assert next(trace,None) is None
            assert r['correct']==correct
            assert r['pred']==pred
        else:
            assert run['calls']>0

    ts=run['tokens']
    orig=item['token_ids']

    first=next(
        (k for k,(a,b) in enumerate(zip(ts,orig)) if a!=b),
        None if ts==orig else min(len(ts),len(orig))
    )

    assert first is None or first>=target

    r.update(
        id=i,
        mode=modes[m],
        arm=arm,
        target=target,
        error_block=s,
        pos=pos,
        first_difference=first,
        control_correct=correct,
        control_pred=pred,
        gold=c['gold'],
        token_ids=ts,
        text=tok.decode(ts,skip_special_tokens=True),
        steps=run['steps'],
        bf_calls=run['calls'],
        signature=signature,
        source=str(tr)
    )

    save(dest,r)

    print(
        'Verified',len(list(out.glob('*_k4v4_*.json'))),
        '/60',dest.stem,
        pred,'->',r['pred'],
        'correct',correct,'->',r['correct'],
        'first',first,flush=True
    )

files=sorted(out.glob('*_k4v4_*.json'))
assert len(files)==60

with zipfile.ZipFile(out/'h4.part','w',zipfile.ZIP_DEFLATED) as z:
    for f in files+[out/'h4.py',out/'h4_replay.py']:
        z.write(f,f.name)

(out/'h4.part').replace(out/'h4.zip')
(out/'FINISHED').write_text('60/60\n')
print('COMPLETE',out/'h4.zip')
