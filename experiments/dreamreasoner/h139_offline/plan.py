"""Count H139 controlled continuations using exact observed prefixes and action schedules."""
from pathlib import Path
import orjson as js,pandas as pd,hashlib,gzip
from collections import defaultdict, Counter
D=Path(__file__).resolve().parent
def sha(x):return hashlib.sha256(x).hexdigest()
def sig(x):return sha(js.dumps(x))
def read(n):return pd.read_csv(D/n,low_memory=False)
def lines(n):return map(js.loads,gzip.open(D/(n+'.jsonl.gz')))
def save(rows,n):
    pd.DataFrame(rows).to_csv(D/(n+'.csv'),index=False,lineterminator='\n',float_format='%.12g')
def node(k,b,s,ph,code,q):
    u=iv[k]
    return sig([u.uid,u.mode,u.platform,b,s,ph,code,q])
for name in ['inputs.json','shift_inputs.json']:
    for k,h in js.loads((D/name).read_bytes()).items():assert sha((D/k).read_bytes())==h
iv={r.key:r for r in read('inventory.csv').itertuples()}
anchors=defaultdict(set);index={};info={};paths={};status=[];states=[];arms=[];evidence=[];progs={}
for k,n,b,s,ph,code,c,w,q,ed,total in lines('matches'):
    info[k,n]=ph
for file in ['windows','shiftwindows']:
    for k,n,d,e,steps,b,last,*extra in lines(file):
        if k not in paths:
            u=iv[k];eos=any(t in (151643,151645) for _,t in last)
            stop='rewind' if u.src=='H31' else 'incomplete' if not u.complete else 'eos' if eos else 'cap' if b+32>=24576 else 'short_cap'
            paths[k]=(n,d,e,{},stop)
            status.append(dict(key=k,trace_sha=u.sha,path=d,steps=n,edits=len(e),last_block=b,eos=int(eos),status=stop))
        N,dh,ed,wins,stop=paths[k]
        assert (n,d,e)==(N,dh,ed)
        for j,r in steps.items():
            i=int(j);assert wins.setdefault(i,r)==r
        if extra:
            for i,ph in extra[0]:assert info.setdefault((k,i),ph)==ph
for (k,i),ph in info.items():
    b,s,h,t,p,q,c,w=paths[k][3][i]
    a=node(k,b,s,ph,sig([h,t,p]),q)
    anchors[a].add((k,i));index[k,i]=a
def usable(k):return paths[k][4] in ['eos','cap']
def candidate(k):return iv[k].src!='H31'
def prefer(v):
    k,n=v
    return (not candidate(k),not usable(k),iv[k].src!='H115',k,n)
def action(k,i,j,y):
    # Return the explicit edit to the default decoder, if any.
    b,s,h,t,p,q,c,w=paths[k][3][i]
    return [] if q==[j] and t[h.index(j)]==y else [[i,[j],[y]]]
def budget(group,sid,ex,kind,pos,prev,main,aligned,count):
    k,i=ex;a=index[k,i];opts=sorted(anchors[a],key=prefer)
    root,n=opts[0];u=iv[root]
    b,s,h,t,p,q,_,_=paths[root][3][n];x=int(pos);tx=t[h.index(x)]
    assert i==n and x in h
    y=min((v for v in h if v!=x),key=lambda j:(-p[h.index(j)],j),default=None)
    ty=t[h.index(y)] if y!=None else None
    prior=[e for e in paths[root][2] if e[0]<n]
    stage='sole' if y==None else 'unlabelled' if kind not in ['Pure','Mixed'] else 'rewind_only' if not candidate(root) else 'include'
    item=dict(group=group,sid=sid,node=a,mode=u.mode,kind=kind,uid=u.uid,platform=u.platform,bench=u.uid.split('/')[0],main=main,
      aligned=aligned,source_count=count,representative=root,trace_sha=u.sha,prefix_sha=info[root,n],n=n,block=b,step=s,pos=x,previous=prev,
      token=tx,p1=p[h.index(x)],competitor=y,other_token=ty,masks=len(h),native_count=len(q),prior_edits=len(prior),stage=stage,
      complete_source=int(usable(root)),n_candidates=len(opts))
    if stage=='sole':states.append(item);return
    good=defaultdict(list);future={};proposed={}
    for kk,j in opts:
        total,dh,ed,rows,stop=paths[kk]
        assert j==n and rows[j][:6]==[b,s,h,t,p,q]
        assert [e for e in ed if e[0]<j]==prior
        c,w=rows[j][-2:];reveal='';second=None
        if (c,w)==([x],[tx]):reveal='A'
        elif (c,w)==([y],[ty]) and j+1 in rows:
            second=rows[j+1];bb,ss,hh,tt,pp,qq,cc,ww=second
            assert bb==b and ss==s+1 and set(hh)==set(h)-{y} and x in hh
            tf=tt[hh.index(x)]
            if candidate(kk):future[sig(second[:6])]=(kk,tf)
            if cc==[x]:
                if ww==[tf]:reveal+='B'
                if ww==[tx]:reveal+='C'
        last=j+int('B' in reveal or 'C' in reveal)
        later=sum(e[0]>last for e in ed)
        ok=bool(reveal) and usable(kk) and not later
        if ok:
            for role in reveal:good[role].append(kk)
        evidence.append(dict(group=group,sid=sid,key=kk,n=j,candidates=reveal,chosen=js.dumps(c).decode(),
          next_chosen=js.dumps(second[-2]).decode() if second else '',forecast=second[3][second[2].index(x)] if second else None,
          later_edits=later,status=stop,eligible=int(ok)))
    if len(future)>1:stage='forecast_conflict'
    if any(len({paths[k0][1] for k0 in keys})>1 for keys in good.values()):stage='suffix_conflict'
    tf=None
    if len(future)==1:fk,tf=next(iter(future.values()))
    item.update(stage=stage,forecast=tf,relation='unknown' if tf is None else 'same' if tf==tx else 'different')
    for role in 'ABC':
        dep=role=='C' and tf is None
        if role=='A':program=prior+action(root,n,x,tx)
        else:
            program=prior+action(root,n,y,ty)
            if tf is None:program=program+[[n+1,[x],['forecast' if role=='B' else tx]]]
            else:program=program+action(fk,n+1,x,tf if role=='B' else tx)
        chosen=good[role][0] if good[role] else ''
        if chosen:assert paths[chosen][2]==program
        # Program equivalence is checked below against observed prefix overlaps.
        recipe=[u.platform,u.uid,u.mode,program]
        key=sig(recipe);progs[key]=recipe
        item[role+'_src']=chosen
        item[role+'_job']=key
        arms.append(dict(group=group,sid=sid,mode=u.mode,kind=kind,uid=u.uid,stage=stage,role=role,n=n,node=a,
           job=key,existing=chosen,conditional=int(dep),condition='after B, run C if token(+2) differs from token(+1)' if dep else '',
           known=int(role=='A' or tf!=None),evidence=len(good[role])))
    states.append(item)
d=read('at_plus1.csv.gz')
for sid,g in d.groupby('key1',sort=True):
    r=g.iloc[0];k=r.key;n=int(r.n)
    assert g.kind.nunique()==1 and g.pos.nunique()==1 and g.at1.nunique()==1
    assert {index[k1,n1] for k1,n1 in zip(g.key,g.n)}=={index[k,n]}
    b,s,h,t,p,q,_,_=paths[k][3][n]
    assert sig([r.uid,r['mode'],b,s,info[k,n],sig([h,t,p]),q,int(r.pos)])==sid
    assert r.at1==t[h.index(r.pos)] and s==r.step+1
    budget('original',sid,(k,n),r.kind,r.pos,int(r.old),int(g.main.max()),int(g.full_history.max()),len(g))
t=read('timing.csv').set_index('id')
for r in read('joined_predictions.csv').itertuples():
    a=t.loc[r.id]
    assert index[a.left,a.ln]==index[a.right,a.rn]
    budget('shifted','shift_'+str(r.id),(a.left,int(a.ln)),r.kind,r.pos,r.old,1,1,1)
    states[-1]['observed_other']=r.other
save(status,'coverage');save(states,'states');save(arms,'roles_raw');save(evidence,'evidence')
(D/'programs.json.gz').write_bytes(gzip.compress(js.dumps(progs),mtime=0))
p=pd.DataFrame(states)
print(p.groupby(['group','stage','kind'],dropna=False).size())
v=pd.DataFrame(arms).query("stage=='include'")
print(v.groupby(['group','role']).agg({'existing':lambda x:sum(x!=''),'job':['size','nunique'],'conditional':'sum'}))
print('Mixed existing',sum(g.existing.nunique()>1 and '' in g.existing.values for _,g in v.groupby('job')))
