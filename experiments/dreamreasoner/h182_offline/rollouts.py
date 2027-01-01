"""Filter H180 one-shot inventory by verified starting history and exact native action."""
from audit import *
def budget(jobs):
    iv=pd.read_csv(W/'inventory.csv').set_index('key')
    history=np.memmap(W/'history.bin',mode='r',dtype='V32')
    def key(k,n):
        return history[int(iv.at[k,'offset'])+n-1].tobytes().hex()
    rows=[]
    for d in jobs:
        ix=d['job']
        h=d['hidden']
        p,b=d['qpos'],d['bf_probs']
        r=h[b.index(max(b))]
        assert p in h and iv.at[d['key'],'sha']==d['source_sha']
        hist=key(d['key'],d['n'])
        codes=[pos+32*d[a][h.index(pos)]+1 for pos,a in [(p,'tokens'),(r,'tokens'),(p,'bf_tokens'),(r,'bf_tokens')]]
        for arm,code in zip('ABCD',codes):
            rows.append(dict(input_id=int(ix),uid=d['uid'],mode=d['mode'],hist=hist,arm=arm,code=code,source=d['key'],
                kind='same' if p==r else 'Pure' if len(set(codes))==2 else 'Mixed'))
    a=pd.DataFrame(rows)
    # Scan all histories, including nonprimary states absent from the H180 action index.
    actual=np.memmap(W/'choice.bin',mode='r',dtype='<i4')
    wanted={bytes.fromhex(v) for v in set(a['hist'])}
    donors,partial,conflict={},{},set()
    for k,r in iv.iterrows():
        start=int(r.offset+max(0,r['last']-1))
        end=int(r.offset+r.steps)
        for i in range(start,end):
            h=history[i].tobytes()
            if h not in wanted:continue
            c=int(actual[i])
            action=(h.hex(),c if c>=0 else -c-1)
            if not r.end_ok:
                partial[action]=k
                continue
            prior=donors.get(action)
            if prior and iv.at[prior[1],'out_sha']!=r.out_sha:conflict.add(action)
            priority=(int(r.direct),int(r.complete),int(r.src=='H115'))
            if not prior or priority>prior[0]:donors[action]=(priority,k)
    tasks={}
    assigned=[]
    for r in a.itertuples():
        act=(r.hist,r.code)
        donor=donors[act][1] if act in donors and act not in conflict else ''
        if donor:
            assert iv.at[donor,'uid']==r.uid and iv.at[donor,'mode']==r.mode
        job=('ready',donor) if donor else (('native',r.source) if r.arm=='A' and act not in conflict else act)
        if act not in tasks:tasks[act]=job
        assigned.append(dict(job=str(tasks[act]),donor=donor,ready=bool(donor),partial=partial.get(act,''),
              direct=bool(donor and iv.at[donor,'direct']),conflict=act in conflict))
    x=pd.concat([a,pd.DataFrame(assigned)],axis=1)
    write(x,'one_shot')
    print('unresolved slots',x.job.isna().sum())
    y=x[x.job.notna()]
    print(y.groupby(['mode','kind','arm']).ready.agg(['size','sum']).to_string())
    print('jobs', y.job.nunique(),'missing', y[y.ready==False].job.nunique(),'conflicts',y.conflict.sum())
    print(y[(y.ready==True)&(y.arm=='B')&(y.kind!='same')][['input_id','uid','mode','kind','donor','direct']])
    p=pd.read_csv(W/'pilot_states.csv')
    g=pd.read_csv(W/'pilot_jobs.csv')
    assert len(p)==76 and len(g)==g.job.nunique()==155
    g.groupby(['mode','arm','partial']).size().rename('jobs').to_csv(O/'pilot_counts.csv')
if __name__=='__main__':
    budget(plan())
