from common import *
import zipfile,orjson
cover=source('h169_offline','coverage.csv') if (R/'h169_offline/SHA256.txt').exists() else pd.read_csv(R/'h169_offline/coverage.csv')
save(cover.groupby('src').agg(traces=('key','size'),paired=('paired','sum')).reset_index(),'inventory')
data=[]
cols='src uid mode state block masks gate order token_bf qmax bmax g bg m fingerprint'.split()
for k in sources:
    d=source('h172_offline',k+'.csv.gz',usecols=cols)
    assert d.src.eq(k).all()
    data.append(d)
a=pd.concat(data,ignore_index=True)
assert len(a)==720880
assert a.uid.notna().all()
print('H172',len(a),a.uid.nunique())
# H144 and H168 are separate small diagnostic replays. Do not mix into the main inference panel.
x=source('h173_offline','h144_states.csv.gz')
y=source('h173_offline','h144_positions.csv.gz')
u=source('h173_offline','h168_states.csv.gz')
diag=[]
def diagrow(src,uid,mode,state,p,r,t,b):
    if len(p)<2:return
    i,j=np.argmax(p),np.argmax(r)
    diag.append(dict(src=src,uid=uid,mode=mode,state=state,masks=len(p),qmax=max(p),bmax=max(r),
        order=int(i!=j),token_bf=int(b[j]!=t[j]),g=np.log(max(p)/sorted(p)[-2]),bg=np.log(max(r)/sorted(r)[-2])))
for v in x.itertuples():
    g=y[(y.input_sha==v.input_sha)&(y['mode']==v.mode)]
    diagrow('H144',v.uid,v.mode,v.input_sha,g.qp.values,g.bp.values,g.qt.values,g.bt.values)
f=R/'h168_diagnostics/H168_diagnostics88.zip'
files[str(f)]=sha(f)
assert files[str(f)]=='ce4a74e05ee948c85874a4439e6e87ec2e4a2a2700281b75bcb87181dee73ef2'
with zipfile.ZipFile(f) as z:
    for v in u.itertuples():
        r=orjson.loads(z.read(v.id+'.json'))
        q=r['quant'];b=r['bf']
        assert q['tokens']==r['reference'][1] and q['confidence']==r['reference'][2]
        diagrow('H168',v.uid,v.mode,v.state,q['confidence'],b['confidence'],q['tokens'],b['tokens'])
d=pd.DataFrame(diag)
print('extra before filtering',d.groupby('src').size())
save(d,'diagnostic')
a=pd.concat([a,d],ignore_index=True)
a['strict']=a.masks.gt(1)&a.g.gt(0)&a.bg.gt(0)&a.bmax.le(.90)&a.qmax.le(.90)
a['study']=a.src.isin(sources)
a['Y']=2*a.token_bf+a.order
a['index']=np.arange(len(a))
a['primary']=a.strict&a.study&~a.duplicated(['mode','uid','state','fingerprint'])
a['unique']=a.strict&a.study&~a.duplicated(['mode','uid','state'])
a['fold']=a.uid.map({v:int(hashlib.sha256(('172:'+v).encode()).hexdigest()[:10],16)%5 for v in a.uid.unique()})
assert a.loc[a.strict,['g','bg','qmax','bmax']].notna().all().all()
save(a.groupby(['src','mode','strict','Y']).agg(n=('state','size'),tasks=('uid','nunique'),primary=('primary','sum'),unique=('unique','sum')).reset_index(),'coverage')
print(a.groupby(['src','mode'])[['strict','primary','unique']].sum())
print('strict test',a.primary.sum(),a[a.primary].uid.nunique(),a[a.primary].Y.value_counts().to_dict())
a.to_csv(O/'panel.csv.gz',index=False,compression={'method':'gzip','compresslevel':1,'mtime':0})
record('panel_inputs',files)
