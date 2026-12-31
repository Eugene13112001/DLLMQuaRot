"""Post hoc difference between quantizers, keeping repeated tasks together."""
from extract import O,np,pd
d=pd.read_csv(O/'changed.csv')
d['both_rates']=100.*(d.dactualpct.lt(0)&d.dTpct.lt(0)).where(d.dTpct.notna()).astype(float)
d['both_raw']=100.*(d.dP.lt(0)&d.dT.lt(0))
d['both_counts']=100.*(d.dactual.lt(0)&d.dT.lt(0))
out=[]
for window in ['b8','common_end','own_end']:
    f=d[d.window==window]
    keys=['dP','dT','dactual','dPpct','dTpct','dactualpct','both_counts','both_rates','both_raw']
    a=f.groupby(['uid','mode','outcome'])[keys].mean()
    for k in keys:
        x=a[k].unstack(['mode','outcome']).loc[:,[('K','gain'),('K','loss'),('Q','gain'),('Q','loss')]]
        v=x.to_numpy()
        n=len(x)
        rng=np.random.default_rng(17642+n)
        weights=rng.multinomial(n,np.full(n,1/n),size=20000)
        cnt=weights@np.isfinite(v)
        m=np.nanmean(v,axis=0)
        s=np.array([1,-1,-1,1])
        effect=m@s
        boot=((weights@np.nan_to_num(v))/np.where(cnt>0,cnt,np.nan))@s
        lo,hi=np.nanpercentile(boot,[2.5,97.5])
        inf=(np.nan_to_num(v-m)/np.isfinite(v).sum(axis=0))@s
        p=(1+np.sum(abs(rng.choice([-1,1],(20000,n))@inf)>=abs(effect)-1e-10))/20001
        out.append(dict(window=window,metric=k,tasks=n,K_gain=m[0],K_loss=m[1],Q_gain=m[2],Q_loss=m[3],
                     difference=effect,lo=lo,hi=hi,p=p))
r=pd.DataFrame(out).sort_values('p')
r['holm']=(r.p*np.arange(len(r),0,-1)).cummax().clip(upper=1)
r.to_csv(O/'interaction.csv',index=False)
print(r.round(4).head().to_string(index=False))
