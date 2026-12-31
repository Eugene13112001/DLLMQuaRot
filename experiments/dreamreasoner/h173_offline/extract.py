"""H173 CPU. Validate source snapshots and extract only measured interventions."""
from pathlib import Path
import numpy as np,pandas as pd,orjson as js,hashlib,gzip,json,zipfile
D=Path('out')
O=D/'h173_offline'
O.mkdir(exist_ok=True)
sha=lambda b:hashlib.sha256(b).hexdigest()
def save(a,name):
    pd.DataFrame(a).to_csv(O/(name+'.csv.gz'),index=False,compression={'method':'gzip','mtime':0})
def archive(f,digest):
    assert sha(f.read_bytes())==digest,f
    z=zipfile.ZipFile(f)
    assert z.testzip() is None
    return z
def state144():
    z=archive(Path.home()/'Downloads/h144_summary.zip','65a0c0f37bf321c9ee31eff3f1010aaaaace6b95257adf63e048a0d6b1d507cc')
    for s in z.read('input/SHA256.txt').decode().splitlines():
        h,f=s.split(maxsplit=1)
        assert sha(z.read('input/'+f))==h
    a=pd.read_csv(z.open('input/pilot64.csv'))
    heads=pd.read_csv(z.open('kv_by_head.csv'))
    assert len(heads)==59*2*36*8*2 and heads.status.eq('PASS').all()
    assert not heads.duplicated(['input_sha','mode','field','layer','head']).any()
    assert (heads.filter(regex='_sq$')>=0).all().all()
    heads['cross_sq']=heads.total_sq-heads.local_sq-heads.propagated_sq
    assert (heads.cross_sq.abs()<=2*np.sqrt(heads.local_sq*heads.propagated_sq)+1e-5*heads.bf_sq).all()
    save(heads,'h144_heads')
    rows=[];anchors=[];positions=[]
    for h in heads.input_sha.unique():
        path='results/'+h+'/'
        raw=z.read(path+'state.json')
        assert sha(raw)==js.loads(z.read(path+'done.json'))['state.json']
        x=js.loads(raw);pred=x['predictions']
        assert x['status']=='PASS' and x['input_sha']==h and not any(x['different_bytes'].values())
        assert all(v['repeat_exact'] for v in pred.values())
        for r in x['refs']:
            assert r['exact']
            anchors.append(dict(input_sha=h,pilot_id=r['pilot_id'],mode=r['mode']))
        for mode in 'QK':
            q,b=pred[mode],pred['B'];mask=x['hidden']
            t,u=[np.array(s['tokens']) for s in (q,b)]
            p,r=[np.array(s['probs']) for s in (q,b)]
            assert (p>0).all() and (r>0).all()
            i,j=p.argmax(),r.argmax()
            tie=int(q['ties']!=1 or b['ties']!=1)
            token=int(t[i]!=u[i]);bf=int(t[j]!=u[j]);order=int(i!=j)
            kind='tie' if tie else ['clean','token_only','Pure','Mixed'][2*order+max(token,bf)]
            assert kind==q['kind']
            logd=np.log(p)-np.log(r)
            rows.append(dict(input_sha=h,uid=x['uid'],mode=mode,kind=kind,tie=tie,masks=len(mask),length=x['position_start'],
                qpos=mask[i],bfpos=mask[j],qt=t[i],bt=u[i],order=order,token=token,token_bf=bf,
                order_loss=r[j]-r[i],rank_rms=np.std(logd),common=logd.mean(),token_rate=np.mean(t!=u),
                logp_drift=np.abs(logd).mean(),qmax=p.max(),bmax=r.max()))
            for k,v in enumerate(mask):
                positions.append(dict(input_sha=h,mode=mode,position=v,qt=t[k],bt=u[k],qp=p[k],bp=r[k],logd=logd[k]))
    x=pd.DataFrame(rows)
    anchor=a.merge(pd.DataFrame(anchors),on=['pilot_id','mode'],validate='1:1')
    assert len(anchor)==64 and x.uid.nunique()==32
    save(positions,'h144_positions')
    for level,group in [('layers',['layer']),('states',[])]:
        g=heads.groupby(['input_sha','mode','field']+group)[['total_sq','local_sq','propagated_sq','cross_sq','bf_sq','raw_sq']].sum()
        for k in ['total','local','propagated']:
            g[k]=np.sqrt(g[k+'_sq']/g.bf_sq)
        g['cross']=g.cross_sq/g.bf_sq
        g['local_raw']=np.sqrt(g.local_sq/g.raw_sq)
        g=g.unstack('field')
        g.columns=[('K_' if f=='keys' else 'V_')+k for k,f in g.columns]
        y=g.reset_index().merge(x,on=['input_sha','mode'],validate='m:1')
        save(y,'h144_'+level)
        if not group:return y,anchor
def select(p,i):
    return int(p[i]>.90 or (max(p)<=.90 and p[i]==max(p)))
def state168():
    root=D/'h168_diagnostics'
    z=archive(root/'H168_diagnostics88.zip','ce4a74e05ee948c85874a4439e6e87ec2e4a2a2700281b75bcb87181dee73ef2')
    raw=(root/'jobs.json.gz').read_bytes()
    assert sha(raw)==js.loads(z.read('inventory.json'))['src']
    states=pd.read_csv(root/'states.csv').set_index('id')
    rows=[];samples=[];layer_info=[]
    for a in js.loads(gzip.decompress(raw)):
        key=a['id'];x=js.loads(z.read(key+'.json'));u=states.loc[key]
        q=x['quant'];b=x['bf'];h,t,p,sel,w=x['reference'];i=h.index(a['index'])
        # Rank references are attached by the server, not embedded in jobs.json.gz.
        assert (a['source']=='Rank' and a['original'] is None) or a['original']==x['reference']
        assert q['tokens']==t and q['confidence']==p and q['exact_probs'] and q['exact_tokens']
        assert x['restored']['logits']==q['logits'] and q['top']==t[i] and b['top']==b['tokens'][i]
        assert a['uid']==u.uid==x['uid'] and a['mode']==u['mode']==x['mode']
        target=x['digits'][0]
        assert target==a['target_digit']+15 and (q['top']!=target)==(a['role']=='E')
        assert select(p,i)==u.q_now and select(b['confidence'],i)==u.bf_now
        sid=sha(json.dumps([a['mode'],a['prompt_ids'],a['prefix_ids'],a['block_ids'],a['index']]).encode())
        assert sid==u.state
        meta=dict(id=key,state=sid,mode=a['mode'],uid=a['uid'],role=a['role'],case=a['case'])
        other=max((v for k,v in enumerate(p) if k!=i),default=0.)
        fingerprint=sha(js.dumps([t,p,b['tokens'],b['confidence']]))
        samples.append(dict(**meta,source=a['source'],key=a['key'],step=a['step'],equation=a['eq'],index=a['index'],
             masks=len(h),target=target,alt=x['digits'][1],qtop=q['top'],btop=b['top'],qm=q['margin'],bm=b['margin'],
             qmax=q['pmax'],bmax=b['pmax'],qtrue=q['probs'][0],btrue=b['probs'][0],qnow=u.q_now,bnow=u.bf_now,
             timing=u.target_timing_change,token=u.token_change,group_change=u.group_change,fingerprint=fingerprint,
             order_tie=p.count(max(p))>1 or b['confidence'].count(max(b['confidence']))>1,
             order=int(p.index(max(p))!=b['confidence'].index(max(b['confidence']))),other=other))
        for layer in x['layer_tests']:
            l=layer['layer']
            layer_info.append(dict(**meta,layer=l,**{name+'_'+k:v for name,d in layer['delta'].items() for k,v in d.items()}))
            for name,v in layer['patch'].items():
                assert abs(v['margin']-(v['logits'][0]-v['logits'][1]))<1e-6
                def gain(y,ref,new):return abs(y-ref)-abs(new-ref)
                rows.append(dict(**meta,layer=l,patch=name,margin=v['margin'],ptrue=v['probs'][0],pmax=v['pmax'],top=v['top'],
                   dm=v['margin']-q['margin'],abs_dm=abs(v['margin']-q['margin']),
                   dtrue=v['probs'][0]-q['probs'][0],abs_dtrue=abs(v['probs'][0]-q['probs'][0]),
                   dconf=v['pmax']-q['pmax'],abs_dconf=abs(v['pmax']-q['pmax']),
                   gain_margin=gain(q['margin'],b['margin'],v['margin']),gain_conf=gain(q['pmax'],b['pmax'],v['pmax']),
                   gain_true=gain(q['probs'][0],b['probs'][0],v['probs'][0]),
                   flip=int(v['top']!=q['top']),correct_change=int(v['top']==target)-int(q['top']==target),
                   bf_change=int(v['top']==b['top'])-int(q['top']==b['top']),
                   threshold=int((v['pmax']>.9)!=(q['pmax']>.9)),
                   fixed_competitors=int((v['pmax']>other)!=(q['pmax']>other)) if other and v['pmax']!=other and q['pmax']!=other else np.nan))
    x=pd.DataFrame(samples);z=pd.DataFrame(rows)
    assert len(x)==88 and x.state.nunique()==78 and len(z)==88*36*8 and not z.duplicated(['id','layer','patch']).any()
    assert z.groupby(['state','layer','patch'])[['top','margin','pmax','ptrue']].nunique().max().max()==1
    save(x,'h168_states');save(z,'h168_patches');save(layer_info,'h168_layers')
    return x
def link(x,a,y):
    base=D/'h172_offline'
    audit=json.loads((base/'validation.json').read_bytes())
    allrows=[];anchor=[];overlap=[];coverage=[];bytask=[]
    for f,h in audit['inputs'].items():
        assert sha((base/f).read_bytes())==h
        t=pd.read_csv(base/f,low_memory=False)
        src=t.src.iat[0]
        assert t.groupby(['mode','state']).fingerprint.nunique().max()==1
        if src in ['H64','H82']:
            g=a[a.src==src][['src','key','n','uid','mode','state','input_sha','pilot_id']].merge(t,validate='1:1')
            g=g.merge(x[['input_sha','mode','token','order','token_bf','qpos','bfpos','qt','bt','qmax','bmax','kind']],validate='1:1')
            anchor.append(g)
        overlap.append(y[['id','state','uid','mode','key','fingerprint']].rename(columns={'state':'local_state'}).merge(t,on=['key','uid','mode','fingerprint']))
        d=t.drop_duplicates(['mode','state']).copy()
        d['joint']=d.token*d.order
        d['kind']=np.select([d.order.eq(0)&d.token.eq(0),d.order.eq(0),(d.token+d.token_bf).eq(0)],['clean','token_only','Pure'],default='Mixed')
        coverage.append(dict(src=src,rows=len(t),distinct=len(d),untied=int(((d.g>0)&(d.bg>0)).sum())))
        for tag,w in [('all',d),('untied',d[(d.g>0)&(d.bg>0)]),('gate',d[d.gate==1])]:
            b=w.groupby(['src','mode','uid','kind']).agg(n=('n','size'),order=('order','sum'),token=('token','sum'),joint=('joint','sum')).reset_index()
            bytask.append(b.assign(scope=tag))
            c=b.groupby(['src','mode','kind'])[['n','order','token','joint']].sum().reset_index()
            allrows.append(c.assign(scope=tag))
    h=pd.concat(anchor);v=pd.concat(overlap)
    print('H144 anchors',len(h),'H168 exact output matches',len(v))
    assert len(h)==64
    for df,k in [(h,'matches144_172'),(v,'candidate_matches168_172'),(pd.concat(allrows),'h172_counts'),(pd.concat(bytask),'h172_tasks'),(coverage,'coverage')]:save(df,k)
if __name__=='__main__':
    x,a=state144();y=state168();link(x,a,y)
