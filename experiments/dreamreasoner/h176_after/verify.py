"""Independent counts and comparison with H172's separate logit extraction."""
from extract import O,pd,np,json,file,manifest,hashlib
import sys,scipy
def get(n):return pd.read_csv(O/(n+'.csv.gz'),dtype={'key':str})
a=get('pairs')
c=get('traces')
e=get('events')
w=get('windows')
assert len(a)==3744 and len(c)==1496 and len(w)==len(w.drop_duplicates(['key','window']))
assert a.groupby('design').size().to_dict()=={'order':3670,'value':74}
assert a.base.sum()==1549 and a.primary.sum()==852
assert a[a.primary].uid.nunique()==307
assert e.gate.sum()==222162 and e.known.sum()==182203
assert e.loc[e.known==0,'P'].isna().all()
compare={}
for k in ['H115','H35','H82','H104']:
    r=pd.read_csv(file(172,k+'.csv.gz'),usecols=['key','n','block','step','gate','order','token_bf','token'])
    r=r[r.gate==1].copy()
    r.key=r.key.str.removeprefix('115:')
    t=r.merge(e[e.known==1],on=['key','n','block','step'],validate='1:1')
    compare[k]=len(t)
    print(k,len(t),flush=True)
    assert (t.order==t.P).all() and (t.token_bf==t['T']).all() and (t.token==t.U).all()
assert sum(compare.values())>140000
u=w[w.window=='common_end'].merge(a[a.primary],on='key')
v=u[u.covered.eq(1)&u.delta.abs().eq(1)].copy()
assert v.outcome.value_counts().to_dict()==dict(gain=55,loss=50) and v.uid.nunique()==66
assert len(v[v.kind=='Mixed'])==6
ev={k:t for k,t in e.groupby('key')}
for r in v.itertuples():
    for s in 'AB':
        z=ev[getattr(r,s+'key')]
        end=r.bl+32*((min(r.A_size,r.B_size)-r.bl)//32)
        z=z[z.block.gt(r.bl)&z.block.lt(end)&z.gate.eq(1)]
        assert z.known.eq(1).all()
        for k in ['P','T','actual','gate']:
            assert z[k].sum()==getattr(r,s+k)
    assert r.common==(end-r.bl)//32-1
m=pd.read_csv(O/'means.csv')
m=m[m.scope.eq('main')].set_index(['window','outcome'])
for oo in ['gain','loss']:
    for k in ['P','T','actual','gate']:
        y=v[v.outcome.eq(oo)]
        x=(y['B'+k]-y['A'+k]).groupby(y.uid).mean().mean()
        assert np.isclose(x,m.loc[('common_end',oo),'d'+k])
        assert np.isclose(x+m.loc[('excess',oo),'d'+k],m.loc[('own_end',oo),'d'+k])
r=pd.read_csv(O/'contrasts.csv')
assert len(r)==790 and r.holm_all.ge(r.holm-1e-8).all() and r.holm.ge(r.p-1e-8).all()
f=pd.read_csv(O/'changed.csv')
f=f[f.window=='common_end'].copy()
f['less_order']=f.dactual.lt(0)
f['less_order_rate']=f.dactualpct.lt(0)
f['less_both_rates']=f.less_order_rate&f.dTpct.lt(0)
f['less_both_counts']=f.less_order&f.dT.lt(0)
f['less_raw']=f.dP.lt(0)&f.dT.lt(0)
g=f.groupby(['mode','outcome'])[['less_order','less_order_rate','less_both_rates','less_both_counts','less_raw']].sum()
g['pairs']=f.groupby(['mode','outcome']).size()
print(g.to_string())
g.to_csv(O/'direction.csv')
f.sort_values(['mode','outcome','uid']).to_csv(O/'examples.csv',index=False)
for path,digest in json.loads((O/'inputs.json').read_text()).items():
    with open(path,'rb') as src:assert hashlib.file_digest(src,'sha256').hexdigest()==digest
validation=dict(python=sys.version,numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,
                H172=compare,additional_inputs=manifest,tasks=v.uid.nunique(),branch_counts=len(v)*2,
                covered_gates=int(e.known.sum()),eligible=int(e.gate.sum()),tests=len(r))
(O/'validation.json').write_text(json.dumps(validation,indent=2))
print('OK',sum(compare.values()))
