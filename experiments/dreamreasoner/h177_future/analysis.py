"""Paired risk counts, frequency, positional confidence and changes of still-masked tokens."""
import os
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import t as student
from functools import lru_cache
O=Path('out/h177_future');base=O.parent/'h176_after'
read=lambda f:pd.read_csv(f,dtype={'key':str},low_memory=False)
d=read(base/'pairs.csv.gz');z=read(O/'windows.csv.gz')
v=z[z.unit.eq('H176')];a=v[v.primary]
def holm(p):
    p=np.asarray(p);i=np.argsort(p);a=p.copy()
    a[i]=np.minimum(1,np.maximum.accumulate(p[i]*np.arange(len(p),0,-1)))
    return a
N=20000
@lru_cache(maxsize=6)
def resample(n):
    rng=np.random.default_rng(177008+n)
    return rng.multinomial(n,np.full(n,1/n),size=N).astype(float),rng.choice([-1.,1.],size=(N,n))
records=[]
def test(f,k,scope,h):
    f=f.loc[f.delta.abs().eq(1)&f[k].notna()]
    w=f.groupby(['uid','outcome'])[k].mean().unstack().reindex(columns=['gain','loss'])
    ns=w.count().values
    if min(ns)<5:return
    x=w.to_numpy();means=np.nanmean(x,axis=0);n=len(w)
    boot,sign=resample(n)
    den=boot@np.isfinite(x)
    sim=(boot@np.nan_to_num(x))/np.where(den>0,den,np.nan)
    for name,l in [('gain',[1,0]),('loss',[0,1]),('contrast',[1,-1])]:
        l=np.array(l);est=means@l
        if name=='contrast':
            inf=np.nan_to_num(x-means)/ns@l
        else:inf=np.nan_to_num(x)/ns@l
        if not inf.any():continue
        lo,hi=np.nanpercentile(sim@l,[2.5,97.5])
        p=(1+np.sum(abs(sign@inf)>=abs(est)-1e-10))/(N+1)
        records.append(dict(scope=scope,H=h,metric=k,hypothesis=name,estimate=est,lo=lo,hi=hi,p=p,
             n_gain=(f.delta==1).sum(),n_loss=(f.delta==-1).sum(),tasks=n,gain_tasks=ns[0],loss_tasks=ns[1]))
ks=['dunion','dunionpct','dP','dT','dactual','dPpct','dTpct','dactualpct','dgap','dflip','dnear','dgate','djoint']
groups={'main':a,'one_state':v[v.base],'all_order':v[v.design.eq('order')],'controls':v[v.design.eq('value')],
    'Q':a[a['mode']=='Q'],'K':a[a['mode']=='K'],'Pure':a[a.kind=='Pure'],'Mixed':a[a.kind=='Mixed'],
    'clean':a[a.A_loop.add(a.B_loop).add(a.A_cap).add(a.B_cap).eq(0)&a.both_end.eq(1)],
    'H123A':z[z.unit.eq('H123A')&z.design.eq('order')],'H123A_B':z[z.unit.eq('H123A')&z.design.eq('order')&z.ref.eq('B')],
    'H123A_controls':z[z.unit.eq('H123A')&z.design.eq('value')],'H94':v[v.design.eq('order')&v.source.eq('H94')],
    'H131_links':a[a.source.eq('H131')],'pair_overlap':a[a.pos8&a.common8]}
tail=read(base/'windows.csv.gz').query('window=="tail0"').set_index('key')
groups['no_later_edits']=a[(a.Aedit+a.Bedit+a.key.map(tail.Aedit+tail.Bedit)).eq(0)]
for j in ['aime','math','omni','lcb']:groups[j]=a[a.bench==j]
out=[]
for scope,u in groups.items():
    for h,f in u.groupby('H'):
        x=f.groupby(['uid','outcome'])[ks].mean().reset_index()
        for oo,y in x.groupby('outcome'):
            for k in ks:
                b=f[(f.outcome==oo)&f[k].notna()]
                if len(b):
                    out.append(dict(scope=scope,H=h,outcome=oo,metric=k,pairs=len(b),tasks=y[k].count(),mean=y[k].mean(),
                        pair_mean=b[k].mean(),declined=(b[k]<0).sum(),same=(b[k]==0).sum(),increased=(b[k]>0).sum()))
        if scope in ['main','Q','K','clean','pair_overlap']:
            for k in (ks if scope=='main' else ['dunion','dunionpct','dgap','dflip']):test(f,k,scope,h)
    if scope=='main':
        for h,f in u[u.common8].groupby('H'):
            for k in ['dunion','dP','dT']:test(f,k,'fixed8',h)
pd.DataFrame(out).to_csv(O/'means.csv',index=False)
# H166 manually localized premise, and separate textual cues (weak proxy).
manual=read(O.parent/'h166_offline/shared.csv')
manual=manual[(manual.timing=='before')&manual.family.eq('order')&manual.delta.abs().eq(1)].copy()
manual['earliest']=manual.key.isin(d[d.primary].key)
manual.to_csv(O/'premises.csv',index=False)
cue=read(O.parent/'h166_offline/all.csv.gz')
cue=cue[cue.key.isin(d[d.primary&d.delta.abs().eq(1)].key)].copy()
for label in ['equal_rule','equal_any','equal_firm','w512_rule','w2048_rule']:
    cue['d'+label]=100*(cue['B_'+label]-cue['A_'+label])
    test(cue,'d'+label,'cue',0)
cue.to_csv(O/'markers.csv',index=False)
tests=pd.DataFrame(records)
tests['family']=np.where((tests.scope=='main')&tests.metric.isin(['dunion','dunionpct','dgap','dflip']),'central','additional')
tests['holm']=tests.groupby('family').p.transform(holm)
tests['holm_all']=holm(tests.p)
tests.to_csv(O/'tests.csv',index=False)
print(tests.groupby('family').agg({'p':['min','size'],'holm':'min'}))
# Joints of depth, protocol and quantizer on common support. Compare like with like.
res=[]
for h,y in a[a.delta.abs().eq(1)].groupby('H'):
    for k in ['dunion','dunionpct','dP','dT','dgap','dflip']:
        for spec in ['depth','joint','interaction']:
            f=y.dropna(subset=[k]).copy()
            f['protocol']=f.Asource.where(f.Aarchive!='native','Native')+'->'+f.Bsource
            f['flag']=f.outcome.eq('gain').astype(int)
            f['bin']=f.bl//128
            f['lx']=np.log2(1+f.bl/32)
            f['lx']-=f.lx.mean()
            f['inter']=f.lx*f.flag
            fields=['mode','bin'] if spec=='depth' else ['mode','bench','protocol']
            f=f[f.groupby(fields).flag.transform('nunique')==2].copy()
            if len(f)<15:continue
            u=pd.get_dummies(f[fields].astype(str).agg('|'.join,axis=1),dtype=float)
            cols=['flag','lx'] if spec!='interaction' else ['inter','flag','lx']
            mat=np.column_stack([f[cols],u]).astype(float)
            uid,labels=pd.factorize(f.uid);n=len(f);g=len(labels)
            sw=1/np.sqrt(f.groupby(['uid','outcome']).key.transform('size').to_numpy())
            X=mat*sw[:,None];Y=f[k].to_numpy()*sw
            rank=np.linalg.matrix_rank(X)
            if rank!=np.linalg.matrix_rank(X[:,1:])+1:continue
            inv=np.linalg.pinv(X);coef=inv@Y
            score=np.bincount(uid,weights=inv[0]*(Y-X@coef))
            se=np.sqrt((score@score)*(n-1)/(n-rank)*g/(g-1))
            if se<=1e-12:continue
            rad=student.ppf(.975,g-1)*se
            res.append(dict(H=h,metric=k,spec=spec,pairs=n,tasks=g,estimate=coef[0],lo=coef[0]-rad,hi=coef[0]+rad,
                  p=2*student.sf(abs(coef[0]/se),g-1)))
b=pd.DataFrame(res);b['holm']=holm(b.p)
b.to_csv(O/'depth.csv',index=False)
a[a.delta.abs().eq(1)].groupby(['depth','H','outcome'],observed=True)[ks].agg(['size','count','mean']).to_csv(O/'by_depth.csv')
print('depth',len(b),b.holm.min())
print(tests.query("scope=='main' and hypothesis=='contrast' and family=='central'")[['H','metric','n_gain','n_loss','estimate','lo','hi','p','holm']].round(4).to_string(index=False))
