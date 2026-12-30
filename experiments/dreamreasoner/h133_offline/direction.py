"""Additional contrasts: graded improvement vs deterioration, asymmetry, attenuation and teacher choice."""
from common import *
d=pd.read_csv(D/'events.csv').merge(pd.read_csv(D/'alignment.csv'),on='row',validate='1:1')
b=np.load(D/'bootstrap.npz')
uid=b['uid'];w=b['weights'].astype('f')
res=[];dist=[]
def test(tag,g,m,cond,a,b,metric):
    h=a.dropna(subset=[metric]);z=b.dropna(subset=[metric]) if b is not None else None
    def tab(t):return t.groupby('uid')[metric].agg(['sum','size']).reindex(uid,fill_value=0).to_numpy('f')
    first=h[metric].mean();n1=h.uid.nunique()
    if z is None:second=0;n0=n1;arr=tab(h)
    else:second=z[metric].mean();n0=z.uid.nunique();arr=np.column_stack([tab(h),tab(z)])
    x=first-second
    r=dict(group=tag,kind=g,mode=m,contrast=cond,metric=metric,first=first,second=second,diff=x,n1=len(h),n0=len(z) if z is not None else 0,t1=n1,t0=n0,lo=np.nan,hi=np.nan,p=np.nan)
    if min(n1,n0)>=10:
        M=(w@arr).astype(float);ok=(M[:,1::2]>0).all(1);M=M[ok]
        v=M[:,0]/M[:,1]
        if z is not None:v-=M[:,2]/M[:,3]
        if np.std(v)>1e-10 and len(v)>=.98*len(w):
            r['lo'],r['hi']=np.quantile(v,[.025,.975])
            r['p']=(1+(abs(v-x)>=abs(x)-1.e-10).sum())/(len(v)+1)
            r['slot']=len(dist);full=np.full(len(w),np.nan);full[ok]=v;dist.append(full)
    res.append(r)
for q in ['both','Q','K']:
    for k in ['All','Pure','Mixed']:
        g=d[((d['mode']==q)|(q=='both'))&((d.kind==k)|(k=='All'))]
        a=g[g.delta==1];b=g[g.delta==-1]
        for metric in ['both','numeric_op','adjacent','cos26','shock_rate','nonaligned','persist128','number_change','operator_change','gap']:
            test('F_sign',k,q,'fixed - spoiled',a,b,metric)
        u=g[g.bf_first==g.B]
        for frame,h in [('all',g),('BF_topB',u),('same_origin_BF_topB',u[u.aligned]),('through128',g[g.no_followup])]:
            test('F_net',k,q,frame,h,None,'delta')
        for metric in ['delta','flip','persist128','nonaligned']:
            test('one_way',k,q,'b only - a only',g[g.response=='b'],g[g.response=='a'],metric)
        for metric in ['nonaligned','number_change','operator_change','persist128','flip','delta']:
            test('both_neither',k,q,'BF_topB',u[u.both==1],u[u.response=='neither'],metric)
        test('B_align',k,q,'both - neither',g[g.both==1],g[g.response=='neither'],'nonaligned')
        test('E_net',k,q,'divergent - shared',g[g.persist128==1],g[g.persist128==0],'delta')
        if k=='All':
            test('Mixed',k,q,'Mixed - Pure',g[g.kind=='Mixed'],g[g.kind=='Pure'],'both')
s=pd.DataFrame(res)
for key,t in s.groupby('group'):
    u=t.p.fillna(1).sort_values()
    s.loc[u.index,'holm_group']=np.minimum(1,np.maximum.accumulate(u.to_numpy()*np.arange(len(u),0,-1)))
s.loc[s.p.isna(),'holm_group']=np.nan
save(s,'direction.csv')
np.savez_compressed(D/'secondary_boot.npz',diffs=np.array(dist))
print(s.query("mode=='both' and kind=='All' and group in ['F_sign','F_net','Mixed','one_way','B_align']")[['group','metric','contrast','diff','lo','hi','p','holm_group']].round(4).to_string(index=False))
