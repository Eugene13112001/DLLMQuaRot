"""H148 paired regressions. Independent unit is one uid, no per-step inference."""
from pathlib import Path
import numpy as np,pandas as pd,os
from regression import holm,save,cell
os.chdir(Path(__file__).parent)
p=pd.read_csv('pairs.csv.gz',dtype={'state':str})
d=pd.read_csv('panel.csv.gz')
rng=np.random.default_rng(14803)
B=9999
windows={'prefix':(None,'pre'),'mid':('early','mid'),'late':('early','late'),'thirds':('r1','r3'),'total':(None,'all')}
def design(z,fields):
 # Absorb tiny benchmark categories into the largest for stable leverage in small strata.
 groups=z.bench.copy()
 if 'bench' in fields:
    groups=groups.where(groups.map(groups.value_counts())>=5,groups.value_counts().index[0])
    x=pd.get_dummies(groups,dtype=float)
 else:x=pd.DataFrame({'const':np.ones(len(z))},index=z.index)
 if 'state' in fields:
    x=pd.concat([x,pd.get_dummies(z.state,prefix='s',drop_first=True,dtype=float)],axis=1)
 for f in fields:
    if f not in ('state','bench'):x[f]=z[f]
 return x.astype(float)
def regress(z,X,y,boot=False):
 # Estimate beta per 10 pp higher discrepancy (or higher growth). HC3 variance.
 W=X.to_numpy();target=z[y].to_numpy(dtype=float)*100;focal=z.exposure.to_numpy(dtype=float)*10
 full=np.column_stack([W,focal]);n,k=full.shape
 if n<k+6 or np.linalg.matrix_rank(full)<k or np.ptp(target)==0:return None
 L=np.linalg.pinv(full);A=np.linalg.pinv(W)
 h=np.einsum('ij,ji->i',full,L);h0=np.einsum('ij,ji->i',W,A)
 if h.max()>=.999999:return None
 e=target-full@(L@target);e0=target-W@(A@target)
 beta=(L@target)[-1];se=np.linalg.norm(L[-1]*e/(1-h))
 if se<1e-10:return None
 r=cell(beta,se,n-k+1)
 r.update(n=n,nonzero=int((target!=0).sum()),df=n-k,mean_x=focal.mean()*10,mean_y=target.mean(),
    partial_r2=1-e@e/(e0@e0),loo_base=np.mean((e0/(1-h0))**2)/1e4,loo_plus=np.mean((e/(1-h))**2)/1e4,
    leverage=h.max(),slope_times_mean=beta*focal.mean())
 if boot:
    # Restricted wild bootstrap-t. Design fixed, one independent sign per task.
    extreme=0
    for start in range(0,B,400):
        mult=(rng.integers(0,2,(n,min(400,B-start)))*2-1)
        E=e0[:,None]/np.sqrt(1-h0[:,None])*mult
        T=L@E;R=E-full@T
        den=np.linalg.norm((L[-1]/(1-h))[:,None]*R,axis=0)
        extreme+=int((np.abs(T[-1])>=den*abs(beta/se)).sum())
    r['wild_p']=(1+extreme)/(1+B)
 return r
def paired(x,win,metric):
 z=x.copy().reset_index(drop=True)
 early,late=windows[win]
 def diff(w,m):
    q=z[w+'_'+m+'_Q'];k=z[w+'_'+m+'_K']
    return np.log1p(q)-np.log1p(k) if m=='ncheck' else q-k
 z['level']=diff(early,metric) if early else 0
 z['exposure']=diff(late,metric)-z.level
 z['n1']=diff(late,'ncheck')
 z['n0']=diff(early,'ncheck') if early else 0
 z['len_diff']=np.log1p(z.native_len_Q)-np.log1p(z.native_len_K)
 z['len_mean']=(np.log1p(z.native_len_Q)+np.log1p(z.native_len_K))/2
 z['D_final']=z.h17_Q-z.h17_K
 z['D_initial']=z.native_Q-z.native_K
 z['fix_diff']=z.delta_Q.eq(1).astype(int)-z.delta_K.eq(1).astype(int)
 z['loss_diff']=z.delta_Q.eq(-1).astype(int)-z.delta_K.eq(-1).astype(int)
 assert np.array_equal(z.gap,z.D_final-z.D_initial) and np.array_equal(z.gap,z.fix_diff-z.loss_diff)
 return z
def controls(win):
 return ['bench','n1']+(['n0','level'] if windows[win][0] else [])+(['len_mean','len_diff'] if win in ['total','thirds'] else [])
results=[];obs=[];skips=[]
for win in windows:
 for m in ['value','mixed','only','pure']:
    z=paired(p[p[win]],win,m)
    if m=='value':obs.append(z[['uid','state','bench','gap','exposure','level','n1','n0','D_initial','D_final','fix_diff','loss_diff']].assign(window=win))
    ctrl=controls(win)
    specs={'base':ctrl,'adjusted':ctrl+['state'],'state_only':['state']}
    for spec,fs in specs.items():
        X=design(z,fs)
        r=regress(z,X,'gap',spec=='adjusted' and m=='value')
        assert r
        if spec=='adjusted':
            # Under saturated initial-outcome adjustment, the final gap has identical slope.
            f=regress(z,X,'D_final')
            assert np.isclose(r['beta'],f['beta']) and np.isclose(r['se'],f['se'])
            rf=regress(z,X,'fix_diff');rl=regress(z,X,'loss_diff')
            assert np.isclose(r['beta'],rf['beta']-rl['beta'])
            r['via_fix']=rf['beta'];r['via_loss']=rl['beta']
        results.append(dict(window=win,metric=m,spec=spec,**r))
    if m!='value':continue
    for spec,ix in {'no_terminal':z.noterm,'same':z.native_Q.eq(z.native_K),'nonmath':z.bench.ne('math'),
        'complete':z.complete_Q.eq(1)&z.complete_K.eq(1),'both_wrong':z.state.eq('00'),'both_correct':z.state.eq('11'),
        'discordant':z.native_Q.ne(z.native_K),'full_lengths':(z.full_late if win=='late' else z.minlen.ge(4096) if win=='mid' else None),
        'min_five':z.late5 if win=='late' else None,'length_control':z.clean if win not in ['thirds','total'] else None}.items():
        if ix is None:continue
        part=z[ix]
        X=design(part,ctrl+['state']+(['len_mean','len_diff'] if spec=='length_control' else []))
        r=regress(part,X,'gap')
        if r:results.append(dict(window=win,metric=m,spec=spec,**r))
        else:skips.append(dict(window=win,spec=spec,n=len(part)))
# Count sensitivity: use only full blocks in the common prefix, with actual zero counts retained.
t=pd.read_csv('gates.csv.gz',low_memory=False)
counts=[];countinput=[]
for cap in [1024,4096,8192,0]:
 z=p[p.clean&p.role_Q.eq('native')&p.role_K.eq('native')&p.minlen.ge(cap)].copy()
 z['limit']=cap if cap else z.minlen
 for q in 'QK':
    u=t.merge(z[['tag_'+q,'limit']],left_on='tag',right_on='tag_'+q,validate='m:1')
    u=u[u.block+32<=u.limit]
    z['eligible_'+q]=z['tag_'+q].map(u.groupby('tag').size()).fillna(0)
    z['errors_'+q]=z['tag_'+q].map(u[u.label.isin([1,3])].groupby('tag').size()).fillna(0)
 z['exposure']=(z.errors_Q-z.errors_K)/100 # coefficient reported per ten excess checks
 z['trials']=z.eligible_Q-z.eligible_K
 z['mean_trials']=np.log1p(z.eligible_Q+z.eligible_K)
 z['loglimit']=np.log1p(z.limit)
 countinput.append(z[['uid','state','bench','limit','eligible_Q','eligible_K','errors_Q','errors_K','gap']].assign(cap=cap))
 for spec in ['base','adjusted']:
    fs=['bench','trials','mean_trials']+(['loglimit'] if cap==0 else [])+(['state'] if spec=='adjusted' else [])
    r=regress(z,design(z,fs),'gap')
    assert r
    counts.append(dict(cap=cap,spec=spec,**r))
cs=pd.DataFrame(counts);cs['holm']=holm(cs.p)
save(cs,'counts.csv');save(pd.concat(countinput),'count_inputs.csv')
s=pd.DataFrame(results)
for spec in ['base','adjusted','state_only']:
 for primary in [True,False]:
    ix=s.spec.eq(spec)&s.metric.eq('value').eq(primary)
    s.loc[ix,'holm']=holm(s.loc[ix,'p'])
s.loc[s.wild_p.notna(),'wild_holm']=holm(s.wild_p.dropna())
ix=~s.spec.isin(['base','adjusted','state_only'])
s.loc[ix,'holm']=holm(s.loc[ix,'p'])
save(s,'paired_models.csv');save(pd.concat(obs),'model_inputs.csv');save(pd.DataFrame(skips,columns=['window','spec','n']),'skipped.csv')
# Per-quantizer associations on all usable records. Separate odds of correction and regression.
unpaired=[]
for win,(early,late) in windows.items():
 for q in 'QK':
    u=d[d.usable&d['mode'].eq(q)&d.native_len.ge(1024 if win=='prefix' else 0)].copy()
    u['level']=u[early+'_value'] if early else 0
    u['n0']=np.log1p(u[early+'_ncheck']) if early else 0
    u['n1']=np.log1p(u[late+'_ncheck'])
    u['ln']=np.log1p(u.native_len)
    u['exposure']=u[late+'_value']-u.level
    u['state']=u.native
    u=u.dropna(subset=['exposure'])
    u['loss']=-u.delta
    for label,part in [('all',u),('fix',u[u.native.eq(0)]),('loss',u[u.native.eq(1)])]:
        fs=['bench','n1','state']+(['n0','level'] if early else [])+(['ln'] if win in ['total','thirds'] else [])
        r=regress(part,design(part,fs),'loss' if label=='loss' else 'delta')
        if r:unpaired.append(dict(window=win,quant=q,target=label,**r))
        else:unpaired.append(dict(window=win,quant=q,target=label,n=len(part)))
w=pd.DataFrame(unpaired)
w.loc[w.p.notna(),'holm']=holm(w.p.dropna())
save(w,'individual.csv')
print(s.query("metric=='value' and spec in ['base','adjusted']")[['window','spec','n','mean_x','beta','lo','hi','p','holm','wild_p','loo_base','loo_plus']].round(5).to_string(index=False))
print('Skipped',skips)
print('Minimum corrected p components',s.query("metric!='value' and spec=='adjusted'").holm.min(),'per-mode',w.holm.min())
