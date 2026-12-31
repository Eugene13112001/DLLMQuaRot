"""H168 paired diagnostics. No generation or scoring of completed answers."""
from pathlib import Path
import io, hashlib, gzip, json, zipfile, re, sys, os
import pandas as pd
import numpy as np
from scipy.stats import rankdata

root = Path.cwd()
out = root/'out/h168_diagnostics'
out.mkdir(parents=True,exist_ok=True)
data = Path.home()/'Downloads/H168_diagnostics88.zip'
src = root/'out/h168_offline/jobs.json.gz'
if len(sys.argv)>1:
    data = Path(sys.argv[1])
    src = data.with_name('jobs.json.gz')
sha = lambda b:hashlib.sha256(b).hexdigest()
assert sha(data.read_bytes())=='ce4a74e05ee948c85874a4439e6e87ec2e4a2a2700281b75bcb87181dee73ef2'
z = zipfile.ZipFile(data)
inv=json.loads(z.read('inventory.json'))
assert z.testzip() is None and inv['src']==sha(src.read_bytes())
jobs=json.loads(gzip.decompress(src.read_bytes()))
assert set(inv['meta'])=={j['id'] for j in jobs} and len(jobs)==88
rows, layers, history, singles, patches, headarr=[],[],[],[],[],[]
def save(df,name):
    df.to_csv(out/name,index=False,float_format='%.10g')
def select(h,p):
    # If no position passes 0.9, all maxima are returned. The replay has no fallback ties.
    high={u for u,v in zip(h,p) if v>.90}
    if high:return high
    assert p.count(max(p))==1
    return {h[p.index(max(p))]}
def lens(m):
    return np.subtract(*np.array(m['lens']).T)
def mean(l):
    return np.mean(l) if len(l) else np.nan
def head(x,mode):
    return np.load(io.BytesIO(z.read(x['id']+'_'+mode+'.npy')),allow_pickle=False)
def corr(a,b):
    if min(np.ptp(a),np.ptp(b))==0:return np.nan
    return np.corrcoef(rankdata(a),rankdata(b))[0,1]
for a in jobs:
    key=a['id']
    x=json.loads(z.read(key+'.json'))
    q,b=x['quant'],x['bf']
    j=a['index']
    h,t,p,sel,w=x['reference']
    ops=x['ops']
    idx=h.index(j)
    target=x['digits'][0]
    assert x['mode']==a['mode'] and x['uid']==a['uid'] and x['id']==key
    assert q['tokens']==t and q['confidence']==p and q['top']==t[idx]==15+a['written_digit']
    assert target==a['target_digit']+15 and b['top']==b['tokens'][idx]
    assert (target!=q['top'])==(a['role']=='E') and j in sel
    seq=a['prefix_ids']+a['ids']
    opdigits=[i for i in range(a['start'],a['result']) if 15<=seq[i]<=24]
    assert ''.join(str(seq[i]-15) for i in opdigits)==re.sub('[^0-9]','',a['eq'])
    assert ops==[i-len(a['prefix_ids']) for i in opdigits if i>=len(a['prefix_ids'])]
    assert int(str(a['correct'])[a['j']])==a['target_digit']
    qs=select(h,p)
    bs=select(h,b['confidence'])
    qt=set(sel)
    hidden=[k for k in ops if k in h]
    n=len(hidden)
    missing=[k for k in hidden if t[h.index(k)]!=a['ids'][k]]
    A=head(x,'quant')
    B=head(x,'bf')
    headarr.append((A,B))
    assert A.shape==B.shape==(36,32,8)
    cmp=x['timeline']
    r={k:a[k] for k in ('id','case','role','mode','uid','bench','eq','val','correct','written_digit','target_digit','source','position','step','gap','j','start')}
    r['state']=sha(json.dumps([a['mode'],a['prompt_ids'],a['prefix_ids'],a['block_ids'],j]).encode())
    r['input']=sha(json.dumps([a['prompt_ids'],a['prefix_ids'],a['block_ids'],j]).encode())
    r.update(n_ops=len(ops),n_hidden=n,hidden=int(n>0),unseen_later=sum(a['times'][k]>a['step'] for k in hidden),
             pending_wrong=len(missing),all_top_match=int(n>0 and not missing),n_old=len(a['hits']),n_mask=len(h),
             recorded_set=sorted(qt),native_set=sorted(qs),bf_set=sorted(bs),recorded_native=int(qt==qs),
             q_now=int(j in qs),bf_now=int(j in bs),bf_defer=int(j not in bs),group_change=int(qs!=bs),
             target_timing_change=int((j in qs)!=(j in bs)),token_change=int(q['top']!=b['top']),
             any_token_change=int(t!=b['tokens']),bf_correct=int(b['top']==target),
             hidden_in_q=len(set(hidden)&qs),hidden_in_bf=len(set(hidden)&bs),
             bf_op_first=int(j not in bs and bool(set(hidden)&bs)),
             q_margin=q['margin'],bf_margin=b['margin'],delta_margin=b['margin']-q['margin'],
             q_pmax=q['pmax'],bf_pmax=b['pmax'],q_top=q['top'],bf_top=b['top'],q_conf=p[idx],bf_conf=b['confidence'][idx],
             q_ptrue=q['probs'][0],bf_ptrue=b['probs'][0],ptrue_delta=b['probs'][0]-q['probs'][0],
             abs_margin_delta=abs(b['margin']-q['margin']),n_different_tokens=sum(i!=k for i,k in zip(t,b['tokens'])))
    r['kind']=('both' if r['token_change'] else 'timing_only') if r['bf_defer'] else ('value_only' if r['token_change'] else 'same')
    r['timing']=('all_visible' if not n else 'later' if r['unseen_later'] else 'same_step')
    for tag,m,F in [('q','quant',A),('bf','bf',B)]:
        base=x[m]
        seq=cmp[m]
        assert seq[0]['top']==base['top'] and seq[0]['margin']==base['margin']
        release=next(i for i,s in enumerate(seq) if all(s['block'][k]!=a['mask_id'] for k in ops))
        r['release_delay']=release
        trials=x['operand_tests'][m]
        show=trials['show_'+','.join(map(str,ops))] if ops else base
        hide=trials['hide_'+','.join(map(str,ops))] if ops else base
        if not n:assert show['margin']==base['margin']
        for k,v in [('show',show),('hide',hide),('visible',seq[release]),('end',seq[-1])]:
            r.update({tag+'_'+k+'_'+metric:v[metric] for metric in ('top','margin','pmax')})
            r[tag+'_'+k+'_gain']=v['margin']-base['margin']
            r[tag+'_'+k+'_correct']=int(v['top']==target)
            r[tag+'_'+k+'_ptrue']=v['probs'][0]
        r[tag+'_att_ops']=F[:,:,0].mean() if ops else np.nan
        r[tag+'_att_old']=F[:,:,1].mean() if a['hits'] else np.nan
        r[tag+'_att_prefix']=F[:,:,2].mean()
        r[tag+'_att_self']=F[:,:,3].mean()
        r[tag+'_att_hidden']=F[:,:,5].mean() if n else np.nan
        r[tag+'_att_op_per']=F[:,:,0].mean()/len(ops) if ops else np.nan
        r[tag+'_att_mask_per']=F[:,:,5].mean()/n if n else np.nan
        no=seq[0]['n_other_masked']
        r[tag+'_att_excess']=F[:,:,5].mean()/n-F[:,:,4].mean()/no if n and no else np.nan
        r[tag+'_att_reveal_delta']=(np.array(seq[release]['attention'])[:,0].mean()-F[:,:,0].mean()) if n else np.nan
        att=[];impact=[]
        for k in hidden:
            y=trials['show_'+str(k)]
            att.append(seq[0]['by_position'][ops.index(k)])
            impact.append(y['margin']-base['margin'])
            singles.append(dict(id=key,mode=a['mode'],role=a['role'],uid=a['uid'],model=tag,pos=k,distance=j-k,
                    attention=att[-1],top_pre=base['tokens'][h.index(k)],actual=a['ids'][k],top_after=y['top'],
                    gain=impact[-1],correct=int(y['top']==target)))
        r[tag+'_att_gain_corr']=corr(att,impact) if n>=2 else np.nan
        r[tag+'_att_abs_corr']=corr(att,np.abs(impact)) if n>=2 else np.nan
        r[tag+'_single_best_gain']=max(impact,default=np.nan)
        r[tag+'_single_any_ok']=int(any(trials['show_'+str(k)]['top']==target for k in hidden)) if n else np.nan
        r[tag+'_single_att_max_ok']=int(trials['show_'+str(hidden[np.argmax(att)])]['top']==target) if n else np.nan
        for offset,u in enumerate(seq):
            v=dict(id=key,model=tag,step=u['step'],offset=offset,visible=len(ops)-sum(u['block'][k]==a['mask_id'] for k in ops),
                   top=u['top'],correct=int(u['top']==target),margin=u['margin'],ptrue=u['probs'][0],pmax=u['pmax'])
            v.update(dict(zip(inv['columns'],np.mean(u['attention'],axis=0))))
            history.append(v)
        if x.get('old'):
            for test in ('mask','replace','placebo'):
                u=x['prefix_tests'][(a['mode'] if tag=='q' else 'B')+'_'+test]
                r[tag+'_past_'+test+'_gain']=u['margin']-base['margin']
                r[tag+'_past_'+test+'_correct']=int(u['top']==target)
    ql,bl=lens(q),lens(b)
    assert len(ql)==len(bl)==len(x['layer_tests'])==36
    for i,rec in enumerate(x['layer_tests']):
        assert i==rec['layer']
        row=dict(id=key,mode=a['mode'],uid=a['uid'],role=a['role'],layer=i+1,
                 q_lens=ql[i],bf_lens=bl[i],lens_delta=bl[i]-ql[i],
                 q_ops=A[i,:,0].mean(),bf_ops=B[i,:,0].mean(),q_prefix=A[i,:,2].mean(),bf_prefix=B[i,:,2].mean())
        for part,y in rec['delta'].items():
            for metric,num in y.items():row[part+'_'+metric]=num
        for part,y in rec['patch'].items():
            patches.append(dict(id=key,mode=a['mode'],uid=a['uid'],role=a['role'],layer=i+1,part=part,
                          top=y['top'],correct=int(y['top']==target),gain=y['margin']-q['margin'],
                          margin=y['margin'],ptrue=y['probs'][0],ptrue_gain=y['probs'][0]-q['probs'][0]))
        layers.append(row)
    for k in ('residual','attention','mlp'):
        r[k+'_cos']=mean([u['delta'][k]['cos'] for u in x['layer_tests']])
    for part in rec['patch']:
        vals=[u['patch'][part] for u in x['layer_tests']]
        r[part+'_abs']=mean([abs(y['margin']-q['margin']) for y in vals])
        r[part+'_fixcount']=sum(y['top']==target for y in vals)
    r['kv_gap']=r['prefix_keys_abs']-r['prefix_values_abs']
    r['att_diff']=abs(A[:,:,2]-B[:,:,2]).mean()
    r['late_cos']=mean([u['delta']['residual']['cos'] for u in x['layer_tests'][-12:]])
    r['lens_abs']=abs(bl[-12:]-ql[-12:]).mean()
    rows.append(r)
s=pd.DataFrame(rows)
assert len(history)==inv['nsteps'] and len(s)==88 and len(patches)==88*36*8
assert s.groupby('case').uid.nunique().max()==1 and s.groupby('case')['mode'].nunique().max()==1
E=s.query("role=='E'").set_index('case')
C=s.query("role=='C'").set_index('case')
save(s,'states.csv')
save(pd.DataFrame(layers),'layers.csv')
save(pd.DataFrame(history),'timeline.csv')
save(pd.DataFrame(singles),'single_operand.csv')
save(pd.DataFrame(patches),'patches.csv.gz')

# Rank comparisons using the same selector on both confidence profiles.
s['native_kind'] = np.select([(s.target_timing_change==1)&(s.token_change==1),s.target_timing_change==1,s.token_change==1],
                             ['both','timing_only','value_only'],default='same')
s['timing_not_value']=((s.target_timing_change==1)&(s.token_change==0)).astype(int)
s['later']=(s.unseen_later>0).astype(int)
s['q_delay_corrected']=s.q_visible_correct-s.bf_correct
s['show_versus_bf']=s.q_show_correct-s.bf_correct
s['post_regress']=s.q_visible_correct-s.q_end_correct
s['abs_logits_K_minus_V']=s.prefix_keys_abs-s.prefix_values_abs
s['current_all_top_show']=np.where(s.all_top_match==1,s.q_show_gain,np.nan)
s['same_hidden_gain']=np.where(s.hidden==1,s.q_show_gain,np.nan)
s['delta_at_target']=s.q_conf-s.bf_conf
s['prefix_distance']=s.att_diff
save(s,'states.csv')
E=s[s.role=='E'].set_index('case')
C=s[s.role=='C'].set_index('case')
rng=np.random.default_rng(168)
tests=[];units=[]
def stat(name,group,vals,family):
    v=vals.dropna()
    if not len(v):return
    frame=E.loc[v.index,['uid','mode']].assign(value=v)
    d=frame.groupby('uid').value.mean()
    n=len(d);x=d.values
    assert n<=19
    def sums(x):
        a=np.zeros(1)
        for t in x:a=np.r_[a+t,a-t]
        return np.sort(a)
    a,b=sums(x[:n//2]),sums(x[n//2:])
    lim=abs(x.sum())-1e-10
    p=1 if lim<=0 else min(1.,2*np.searchsorted(b,-lim-a,side='right').sum()/(len(a)*len(b)))
    ci=np.quantile(rng.choice(x,(20000,n)).mean(1),[.025,.975]) if n>=5 else [np.nan]*2
    tests.append(dict(family=family,measure=name,group=group,rows=len(v),tasks=n,positive=sum(x>1e-9),
                      negative=sum(x< -1e-9),estimate=x.mean(),lo=ci[0],hi=ci[1],p=p))
    units.extend(dict(measure=name,group=group,uid=k,value=t) for k,t in d.items())
for group in ['all','Q','K']:
    a=E if group=='all' else E[E['mode']==group]
    b=C.loc[a.index]
    for metric in ['hidden','later','bf_defer','token_change','group_change','abs_margin_delta','late_cos',
                   'prefix_distance','q_att_mask_per','q_att_excess','q_att_prefix','same_hidden_gain']:
        stat('E-C_'+metric,group,a[metric]-b[metric],'matched')
    u=a[a.hidden==1]
    for metric in ['q_show_gain','current_all_top_show','q_att_reveal_delta','q_att_gain_corr',
                   'q_att_abs_corr','q_delay_corrected','show_versus_bf','post_regress','abs_logits_K_minus_V']:
        stat('E_'+metric,group,u[metric],'local')
    for metric in ['q_past_mask_gain','q_past_replace_gain']:
        stat('E_'+metric,group,a[metric],'prior')
    stat('E_past_replacement_minus_placebo',group,a.q_past_replace_gain-a.q_past_placebo_gain,'prior')
t=pd.DataFrame(tests)
for fam,f in t.groupby('family'):
    p=f.p.sort_values()
    t.loc[p.index,'holm']=np.minimum(1,np.maximum.accumulate(p.values*np.arange(len(p),0,-1)))
save(t,'tests.csv');save(pd.DataFrame(units),'task_effects.csv')
# Familywise randomization of signed task means across all 1152 heads for each contrast.
ha=np.array(headarr).astype(float)
prefix=inv['columns'].index('prefix')
mask=inv['columns'].index('ops_masked')
assert s.id.tolist()==sum(([f'{i:02}E',f'{i:02}C'] for i in range(44)),[])
gaps=[('prefix',ha[:,0,:,:,prefix]),('prefix_abs_error',abs(ha[:,0,:,:,prefix]-ha[:,1,:,:,prefix])),
      ('hidden_mass_per_operand',ha[:,0,:,:,mask]/s.n_hidden.replace(0,np.nan).to_numpy()[:,None,None])]
headtests=[]
for label,v in gaps:
    g=(v[::2]-v[1::2]).reshape(44,-1)
    mat=pd.DataFrame(g).groupby(E.uid).mean().dropna().to_numpy()
    n=len(mat)
    if n<=14:
        signs=1-2*((np.arange(2**n)[:,None]>>np.arange(n))&1)
    else:
        signs=rng.choice([-1,1],(20000,n));signs[0]=1
    den=np.maximum(np.linalg.norm(mat,axis=0),1e-12)
    maxima=np.concatenate([np.max(abs(chunk@mat)/den,axis=1) for chunk in np.array_split(signs, max(1,len(signs)//512))])
    for i,score in enumerate(abs(mat.sum(0))/den):
        p=np.mean(maxima>=score-1e-10)
        headtests.append(dict(contrast=label,layer=1+i//32,head=1+i%32,tasks=n,estimate=mat[:,i].mean(),
                              maxT=p,adjusted=min(1.,p*len(gaps))))
save(pd.DataFrame(headtests),'head_tests.csv')
summaries=[]
for sub,f in [('all',s),('distinct',s.drop_duplicates('state')),('native_match',s[s.recorded_native==1]),
              ('exclude2057',s[s.uid!='aime/2057']),('all_top_match',s[s.all_top_match==1]),
              ('hidden',s[s.hidden==1]),('same_step',s[s.timing=='same_step']),('later',s[s.timing=='later']),
              ('no_demo',s[s.case!=0])]:
    for (m,role),a in f.groupby(['mode','role']):
        v=dict(subset=sub,mode=m,role=role,n=len(a),tasks=a.uid.nunique())
        for col in ['bf_correct','bf_defer','group_change','target_timing_change','q_show_correct','bf_show_correct',
                    'q_visible_correct','q_end_correct','hidden','q_now','later','all_top_match']:
            v[col]=a[col].sum()
        for col in ['q_margin','bf_margin','q_show_margin','q_visible_margin','late_cos','lens_abs','prefix_distance','prefix_keys_abs','prefix_values_abs']:
            v[col]=a[col].mean()
        summaries.append(v)
save(pd.DataFrame(summaries),'summary.csv')
save(pd.DataFrame(patches).groupby(['mode','role','part','layer'],as_index=False).agg(
     n=('id','size'),correct=('correct','sum'),gain=('gain','mean'),abs_gain=('gain',lambda v:abs(v).mean())),'patch_summary.csv')
for col in ['kind','native_kind']:
    save(s.groupby(['mode','role',col],as_index=False).size(),col+'.csv')
print('verified',len(s),'jobs',len(history),'steps',len(patches),'patches',s.uid.nunique(),'tasks')
print(t[t.group=='all'].round(6).to_string(index=False))
print(pd.DataFrame(headtests).groupby('contrast').adjusted.min())
