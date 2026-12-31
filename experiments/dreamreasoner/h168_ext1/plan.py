"""Freeze H167 cases, one matched correct digit per case and complete pre-intervention states."""
import sys,hashlib,gzip,zipfile,orjson as js,pandas as pd,numpy as np,re
from pathlib import Path
from collections import defaultdict, Counter
R=Path.cwd()/'out'
O=R/'h168_offline'
O.mkdir(exist_ok=True)
sys.path.insert(0,str(R/'h144_offline'))
import inventory as inv
def src(i,n):
    f=R/f'h{i}_offline'/n
    assert inv.hashed(f)=={l[66:]:l[:64] for l in (f.parent/'SHA256.txt').read_text('utf-8-sig').splitlines()}[n]
    return f
def read(i,n):return pd.read_csv(src(i,n),low_memory=False)
d=read(167,'digit_steps.csv.gz')
iv=read(144,'inventory.csv').query("platform=='H200' and ready==1").drop_duplicates('sha').set_index('sha')
cat=read(160,'catalog.csv').set_index('sha')
gold=read(165,'texts.csv').set_index('digest').gold
errors=d[(d.ndiff==1)&(d.err==1)].sort_values(['uid','mode','result'])
assert len(errors)==44 and errors.sha.isin(iv.index).all()
ok=d[(d.ndiff==0)&d.sha.isin(iv.index)].copy()
errors=pd.concat([errors[errors['eq']=='5588-1692'],errors[errors['eq']!='5588-1692']])
pairs=[];used=set()
for k,x in enumerate(errors.itertuples()):
    pool=ok[(ok['mode']==x.mode)&(ok.uid==x.uid)]
    if not len(pool): pool=ok[(ok['mode']==x.mode)&(ok.bench==x.bench)]
    pool=pool.copy()
    pool['cost']=10000*(pool.uid!=x.uid)+1000*(pool['eq']!=x.eq)+100*(pool.op!=x.op)+30*(pool.width!=x.width)+15*(pool.j!=x.j)+10*(pool.same_block!=x.same_block)+5*pool.index.isin(used)+abs(pool.position-x.position)/32+abs(np.log2((pool.start+32)/(x.start+32)))
    if k==0:pool=pool[pool.sha.str.startswith('da50ef85')&(pool['eq']==x.eq)&(pool.j==1)]
    idx=pool.cost.idxmin();used.add(idx)
    for label,i in [('E',x.Index),('C',idx)]:
        row=d.loc[i].to_dict()
        a=iv.loc[row['sha']]
        assert row['mode']==a['mode'] and row['uid']==a.uid
        row.update(id=f'{k:02d}{label}',case=k,role=label,source=a.src,key=a.key,proof=a.prompt_proof,
                 original_grade=cat.loc[row['sha'],'grade'],gold=gold[row['digest']])
        pairs.append(row)
plan=pd.DataFrame(pairs)
plan.to_csv(O/'pairs.csv',index=False)
print('frozen',plan.groupby(['mode','role']).size(),len(used),'controls',flush=True)
wanted=set(plan.sha)
blobs={}
for part in ['native','edits']:
    lookup=read(155,part+'_catalog.csv').set_index('key').sha.to_dict()
    for key,u,m,source,blocks,_ in map(js.loads,gzip.open(src(155,part+'.jsonl.gz'))):
        if lookup[key] in wanted:blobs[lookup[key]]=blocks
assert set(blobs)==wanted
pred={}
keys=set(plan.key)
for k,raw in inv.rawstream({k for k in keys if inv.iv[k]['src'] not in ['Rank','Native','H31']}):
    if k not in keys:continue
    ix=plan[plan.key==k]
    if inv.sha(raw)!=ix.iloc[0].sha:continue
    # Some sources include headers, identify the block/step by the position mask.
    need=set(zip(ix.result+ix.j-ix.position,ix.position))
    for rec in inv.lines(raw):
        if isinstance(rec,dict) and 'hidden' not in rec:continue
        if isinstance(rec,list) and len(rec)<8:continue
        b,s,q,c,h,t,p,w,*_=inv.unpack(rec)
        for pos in c:
            if (b,pos) in need:pred[k,b,pos]=[h,t,p,c,w]
    keys.remove(k)
    if not keys:break
print('raw predictions',len(pred),'unavailable',keys,flush=True)
jobs=[]
for row in pairs:
    uid=row['uid'];h=row['sha'];k=row['key']
    pr=next(v for v in (inv.tok.encode(x,add_special_tokens=False).ids for x in inv.prompts[uid])
            if inv.sha(js.dumps(v))==iv.at[h,'ids_sha'])
    assert pr and inv.sha(js.dumps(pr))==iv.at[h,'ids_sha'],k
    b=row['result']+row['j']-row['position'];j=row['position'];n=row['step']
    blocks=blobs[h]
    prefix=[x for start,v,t in blocks if start<b for i,x in enumerate(v) if start+i>=0]
    ids,times=next((v,t) for start,v,t in blocks if start==b)
    assert len(prefix)==b and (b+len(pr))%32==0 and b>=0
    assert times[j]==n and ids[j]==15+row['written_digit']
    orig=pred.get((k,b,j))
    if orig:assert orig[0]==[i for i,t in enumerate(times) if t>=n] and orig[4][orig[3].index(j)]==ids[j]
    lhs=[i-b for i in range(row['start'],row['result']) if i>=b and 15<=ids[i-b]<=24]
    prior=[str(t-15) if 15<=t<=24 else ' ' for t in prefix]
    old=list(re.finditer(r'(?<!\d)'+str(row['val'])+r'(?!\d)',''.join(prior)))
    hits=[list(range(len(pr)+m.start(),len(pr)+m.end())) for m in old if m.end()<b]
    # Compare against a plausible one-digit replacement on correct controls.
    case=pairs[2*row['case']]
    alt=case['written_digit']
    if alt==row['target_digit']:alt=(int(alt)+1)%10
    job=dict(row,id=row['id'],index=j,position_start=b+len(pr),prompt_ids=pr,true_prompt_length=len(pr),
        prefix_ids=prefix,prefill=(len(pr)//32)*32,mask_id=151669,original=orig,ids=ids,times=times,
        operands=lhs,hits=hits,alt=alt,block_ids=[x if t<n else 151669 for x,t in zip(ids,times)])
    jobs.append(job)
assert len(jobs)==88
(O/'jobs.json.gz').write_bytes(gzip.compress(js.dumps(jobs,option=js.OPT_SERIALIZE_NUMPY),mtime=0))
print('jobs',len(jobs),'reference',sum(bool(a['original']) for a in jobs),'size',(O/'jobs.json.gz').stat().st_size)
