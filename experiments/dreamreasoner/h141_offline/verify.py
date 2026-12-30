"""Independent consistency checks on saved results. Run in H141 results directory."""
from common import *
from scipy.stats import rankdata
import sys,json,hashlib,platform,scipy,orjson,tokenizers
def adjust(p):
 return [min(1,max(q*(p>=q).sum() for q in set(p) if q<=u)) for u in p]
read=lambda k:pd.read_csv(k,low_memory=False)
a=read('native.csv.gz')
iv=read('native_inventory.csv')
assert not a.duplicated(['key','n']).any() and len(a)==171953
assert iv.tag.is_unique and len(iv)==1412
assert (a.groupby('key').size().reindex(iv.tag,fill_value=0).values==iv.gates.values).all()
assert (a.b_changed==(a.b_final!=a.b_tok)).all()
assert (a.b_immediate==(a.b_first==1)).all()
assert a.b_wait.ge(1).all()
v=a[(a.src=='H115') & (a.label>=2)]
assert len(v)==52118 and (a.src=='H115').sum()==127157
assert ((v.label==2)==((v.abf==v.a0)&(v.b_teacher==v.b_tok))).all()
def test(t,d):
 assert np.isclose(t['mean'],d.mean()) and t.tasks==len(d)
 assert t.lo<=d.mean()<=t.hi
n=read('native_tests.csv')
for m,g in v.groupby('mode'):
 r=g.groupby(['uid','label']).b_changed.mean().unstack().dropna()
 test(n.query("mode==@m and src=='H115' and contrast=='mixed_minus_pure' and metric=='b_changed'").iloc[0],r[3]-r[2])
e=read('edits.csv.gz');iv2=read('edits_inventory.csv')
assert iv2.key.is_unique and len(iv2)==1333 and len(e)==87131
assert (e.groupby('key').size().reindex(iv2.key,fill_value=0).values==iv2.edits.values).all()
z=e[e.status=='ok'];assert (z.changed==(z.old!=z.final)).all()
h=read('hidden_link.csv.gz')
assert len(h)==20634 and (h.a_change==h.changed).all() and (h.a_wait==h.wait).all()
f=read('forks.csv.gz');assert len(f)==3670 and f.id.is_unique
assert (f.local==(f.third.astype(bool)|f.pair.astype(bool))).all()
assert (f.pair_change==(f.a_written!=f.a_initial).astype(int)+(f.b_written!=f.b_initial).astype(int)).all()
assert (f.groupby('state').pick.sum()==1).all() and f.state.nunique()==1944
w=f[f.pick & f.ref.eq('B')].copy()
assert w.uid.nunique()==311 and len(w)==1651
assert (w[w.delta.notna()].eval('goldB-goldA')==w.delta.dropna()).all()
x=read('examples.csv.gz')
assert set(x.id)==set(w.id) and (x.final_changes.eq(0)==x.route.eq('same_block')).all()
y=x[(x.kind=='Pure')&(x.extra==0)&(x.exact==1)]
assert len(y)==440 and len(y[y.route=='third_only'])==4
c=y[y.still_open==1].groupby('after_two').final_changes.agg(['size',lambda s:int((s>0).sum())])
assert c.values.tolist()==[[156,0],[26,26],[236,128]]
assert x.query("after_two=='agreed' and extra==0").final_changes.sum()==0
r=read('fork_tests.csv')
for m,g in w[(w.kind=='Pure') & (w.masks>2)].groupby('mode'):
 s=g.groupby(['uid',g.firstA.eq(1)|g.firstB.eq(1)]).third.mean().unstack().dropna()
 test(r.query("mode==@m and cohort=='leader' and contrast=='first_flip' and kind=='Pure' and metric=='third'").iloc[0],s[True]-s[False])
b=read('forced.csv');assert len(b)==37 and b.uid.nunique()==26
assert b.AB.gt(0).sum()==30 and b.EC.gt(0).sum()==20
assert b.correct_A.ne(b.correct_B).sum()==25 and b.correct_C.ne(b.correct_E).sum()==6
l=read('h17_links.csv.gz');v0=l[l.clean & l.first_edit]
assert not v0.duplicated(['uid','mode']).any() and len(v0)==1346 and v0.changed.notna().all()
counts={}
for file in sorted(D.glob('*_tests.csv')):
 t=read(file).dropna(subset=['p'])
 for name,g in t.groupby('family'):
  assert np.allclose(adjust(g.p),g.holm,atol=1.e-8)
 counts[file.name]=len(t)
assert len(counts)==8
info=dict(verified=True,native=len(a),native_traces=len(iv),intervention_traces=len(iv2),edits=len(e),single_edits=len(z),hidden=len(h),branches=len(f),distinct=f.state.nunique(),leader=len(w),leader_tasks=w.uid.nunique(),H17=len(l),tests=counts,
 versions=dict(python=sys.version.split()[0],numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,orjson=orjson.__version__,tokenizers=tokenizers.__version__,platform=platform.system()))
(D/'validation.json').write_text(json.dumps(info,indent=2)+'\n',encoding='utf8')
print(info)
