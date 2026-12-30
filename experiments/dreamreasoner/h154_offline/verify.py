from fit import *
import sys
if '--archive' in sys.argv:
 for line in Path('SHA256.txt').read_text().splitlines():
  assert sha(Path(line[66:]).read_bytes())==line[:64]
 html=Path('H154.html').read_text('utf8')
 assert html.count('<details')==html.count('</details>')==918
else:
 for file in ['inputs.json','pair_inputs.json','controls_source.json']:
  for k,b in json.loads(Path(file).read_text()).items():
   h,p=k.split('/',1)
   assert sha(src(int(h),p).read_bytes())==b
v=get('observed.csv.gz').merge(get('visible.csv.gz'),on=['key','n'],validate='1:1')
one=get('single_scored.csv.gz')
s=get('paired_scored.csv.gz')
i=get('inventory.csv')
assert len(i)==572 and i.captures.sum()==82455 and len(s)==841 and len(v)==len(one)==81803
assert len(get('digit_review.csv'))==20
assert np.array_equal(v[['key','n','uid','mode']],one[['key','n','uid','mode']])
assert (one.fold==one.uid.map(fold)).all() and (s['14201']==s.uid.map(fold)).all()
assert np.allclose(np.where(s.L==s.A,s.goldA-s.goldB,s.goldB-s.goldA),s.left_gain,equal_nan=True)
assert np.all(s.L<s.R) and s.state.is_unique
assert (s.Lflip==(s.tokL!=s.Lafter)).all() and (s.Rflip==(s.tokR!=s.Rafter)).all()
m=s[s.conflict]
assert len(m)==718 and m.uid.nunique()==259 and sum(m.signed!=0)==65
assert ((m.signed*m.left_gain)==1).sum()==9 and ((m.signed*m.left_gain)==-1).sum()==5
assert len(m[m.R>=24])==186 and (v.kind!='Same').sum()==32774
assert len(get('fits.csv'))==110 and len(get('influence_fits.csv'))==80
a=get('spill.csv.gz')
assert a.id.equals(s.id) and (a.Ledits<=a.rest).all() and (a.Redits<=a.rest).all()
assert (a.influence[a.conflict]!=0).sum()==511
c=get('controls.csv')
assert c.groupby('state').size().eq(2).all() and (c.pos.isin(range(32))).all()
assert (c.pos.eq(c.L)|c.pos.eq(c.R)).all()
def designbank(data,side=None):
 b,h=matrix(data,side)
 return dict(basic=b.values,geometry=h.values,combined=np.c_[b,h])
vbank=designbank(v,'natural');pbank=designbank(s)
assert list(matrix(s)[0])==json.loads(Path('features.json').read_text())['basic']
hidden={k:z.astype(float) for k,z in np.load('grams.npz').items()}
hidden['all']=sum(hidden.values())/4
params=dict(np.load('models.npz'));ip=dict(np.load('influence_weights.npz'))
inf=get('influence_scores.csv')
def replay(w,key,x):
 return np.c_[np.clip((x-w[key+'_mean'])/w[key+'_sd'],-5,5),np.ones(len(x))]@w[key+'_coef']
def check(y,ref):
 assert np.allclose(y,ref,atol=2e-7,rtol=1e-6)
def both_scores(model,rows,values):
 for t,col in enumerate(['early','changed']):
  check(values[:,t],np.r_[s[model+'_'+col+'_L'],s[model+'_'+col+'_R']][rows])
N=len(s)
for q in 'QK':
 for k in range(5):
  suf=f'_{q}_{k}'
  j=np.flatnonzero((s['mode']==q)&(s['14201']==k))
  z=np.r_[j,j+N]
  r=np.flatnonzero((one['mode']==q)&(one.fold==k))
  for name in pbank:
   for route in ['transfer','within']:
    model=route+'_'+name;key=model+suf
    check(replay(params,key,vbank[name][r]),one.iloc[r][[model+'_early',model+'_changed']].values)
    both_scores(model,z,replay(params,key,pbank[name][z]))
   mix=np.c_[pbank[name][j],pbank[name][j+N]]
   if name=='combined':mix=np.c_[pbank['basic'][z].reshape(2,len(j),-1).transpose(1,0,2).reshape(len(j),-1),pbank['geometry'][z].reshape(2,len(j),-1).transpose(1,0,2).reshape(len(j),-1)]
   check(replay(ip,name+suf,mix),inf[name][j])
  for layer,g in hidden.items():
   model='paired_'+layer;key=model+suf
   idx=params[key+'_row']
   assert np.all(s['14201'].values[idx%N]!=k) and np.all(s['mode'].values[idx%N]!=q)
   L=lambda p:2*(p%N)+p//N
   sim=lambda left,right:(g[np.ix_(left,right)]+g[np.ix_(left^1,right^1)])*.5+1
   both_scores(model,z,sim(L(z),L(idx))@params[key+'_dual'])
   name='layer'+layer if layer!='all' else 'all4'
   idx=ip[name+suf+'_row']
   assert np.all(s['14201'].values[idx]!=k) and np.all(s['mode'].values[idx]!=q)
   check(sim(2*j,2*idx)@ip[name+suf+'_dual'],inf[name][j])
print('All 190 fits replayed. Counts, folds, outcomes and input hashes OK.')
