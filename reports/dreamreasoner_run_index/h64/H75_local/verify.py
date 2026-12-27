exec(open('train.py').read().split("B=read(")[0])
B=read('blocks');E=read('events')
X=np.load('features.npz');Y=np.load('targets.npz');W=np.load('models.npz');P=np.load('predictions.npz')
splits=list(csv.DictReader(open('splits.csv')))
audit=[];detail=[];res=[];cached={}
for r in splits:
 key=r['key'];stage,action,cat,group,route,src=key.split('_')
 if stage not in cached:cached={stage:(X[stage],X[stage+'_ids'])}
 x,ids=cached[stage];b=B[ids]
 if key!=globals().get('prev'):p=P[key];prev=key
 te=np.isfinite(p[:,0]);g=r['hold']
 if route=='cv':te&=b['fold']==int(g)
 if route=='domain':te&=(b['ds']==g if group=='H35' else (b['ds']=='code')==(g=='code'))
 assert te.sum()==int(r['ntest'])
 err=np.max(abs(p[te]-predict(W[r['name']],x[te])))
 assert err<1e-8
 audit.append(dict(**r,error=err))
save('verification.csv',audit);print('verified',len(audit))
for stage in ['pre','first','local','second','third','future']:
 ids=X[stage+'_ids'];b=B[ids];a='h17'
 for route in ['cv','domain']:
  for src in ['both','Q','K']:
   p=P['_'.join([stage,a,'all','H35',route,src])]
   for t in 'QK':
    j=(b['kind']=='H35')&(b['mode']==t)
    y=Y[stage+'_h17_all'];v=p[:,2]-p[:,0];w=v>0
    assert np.array_equal(y,Y[stage+'_h17_pure']+Y[stage+'_h17_mixed'])
    for cat in ['all','pure','mixed']:
     z=Y[stage+'_h17_'+cat]
     u=j&(z!=0);score=auc(z[u]>0,v[u])
     res.append(dict(stage=stage,route=route,src=src,target=t,cat=cat,n=j.sum(),active=u.sum(),direction=score,net=z[j].sum(),selected=(w&j).sum(),selected_net=z[j&w].sum(),delta=-z[j&~w].sum()))
    if src=='both' and route=='cv':
     for i in np.flatnonzero(j):detail.append(dict(stage=stage,bid=ids[i],mode=t,uid=b['uid'][i],block=b['block'][i],net=y[i],p_negative=p[i,0],p_neutral=p[i,1],p_positive=p[i,2],score=v[i],keep=int(w[i])))
save('policy.csv',res);save('oof_h17.csv',detail)
for t in 'QK':
 for k in ['H35','H64']:
  ix=(B['kind']==k)&(B['mode']==t);j=ix[E['bid']]
  print(k,t,ix.sum(),j.sum(),sum(E['swap'][j]),sum(E['h17'][j]))
print('done')
