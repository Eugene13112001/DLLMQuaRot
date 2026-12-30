from stats import *
def results(which):
 a=get('pred_'+which+'.csv.gz');scores=[];effects=[];tops=[]
 models=list(a.columns[a.columns.get_loc('weak'):])
 for (label,route),z in a.groupby(['label','route']):
  groups={'all':z,'history':z[z.history==1]}
  if which=='pair':groups.update(strict=z[z.strict],aligned_out=z[z.same_trace])
  if which=='obs':
   for k,v in z.groupby('source'):groups[k]=v
  for k,v in z.groupby('target'):
   if k!='all':groups['to_'+k]=v
  for q,v in z.groupby('mode'):groups[q]=v
  for group,b in groups.items():
   for name,s in [('all',b),*b.groupby('kind')]:
    key=dict(sample=which,label=label,route=route,subset=group,kind=name)
    y=s.y.to_numpy(bool);g,tasks=pd.factorize(s.uid)
    key.update(n=len(y),tasks=len(tasks),positive=y.sum())
    values={}
    for m in models:
     x=s[m].values;v,h=auc(y,x);values[m]=v,h
     scores.append(dict(**key,model=m,auc=v))
     if group=='all':
      ix=np.argsort(x,kind='stable')[::-1][:max(1,round(len(x)*.2))]
      tops.append(dict(**key,model=m,k=len(ix),hits=y[ix].sum(),precision=y[ix].mean()))
    if min(y.sum(),(~y).sum(),s.uid[y].nunique(),s.uid[~y].nunique())<5:continue
    specs=[(m,'text') for m in models if m.startswith('layer') or m in ['links','exact','geometry','recent']]
    specs+=[('links','state'),('text','state'),('links','weak')]
    if which=='pair':specs+=[('links','h158_current'),('links','h158_all'),('raw','h158_current'),('links','h158_last')]
    for m,r in specs:
     v,h=values[m];u,t=values[r]
     effects.append(dict(**key,method=m,ref=r,auc=v,auc0=u,**contrast(g,v-u,h-t)))
 return scores,tops,effects
if __name__=='__main__':
 parts=[results(w) for w in ['pair','full','obs']]
 for i,k in enumerate(['scores','selection','effects']):
  x=pd.DataFrame(sum([p[i] for p in parts],[]))
  if k=='effects':x=adjust(x,['sample','label','route','subset'])
  save(x,k+'.csv')
  if k=='scores':print(x.query('route=="quant" and subset=="all" and kind=="all"').pivot(index='model',columns=['sample','label'],values='auc').round(4).to_string())
