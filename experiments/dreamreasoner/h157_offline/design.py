from common import *
layers=[8,17,26,35]
def design(d,side):
 alt='R' if side=='L' else 'L'
 b=d['distance adj gap masks same mean p3'.split()].copy()
 b['is_left']=int(side=='L')
 b['left_end']=d.L>=24;b['right_end']=d.R>=24
 for prefix,s in [('wait',side),('open',alt)]:
  b[prefix+'_p']=d['pt'+s]
  b[prefix+'_loc']=d[s]
  for key in ['digit','cue','copies','prev','prevp','next','nextp']:b[prefix+'_'+key]=d[s+key]
  b[prefix+'_enddigit']=(d[s]>=24)*d[s+'digit']
 b['signed_gap']=b.wait_p-b.open_p
 for name in ['distance','gap','same','adj','right_end','masks']:b['orient_'+name]=b.is_left*b[name]
 g={}
 for l in layers:
  g[f'cos{l}']=d['cos'+str(l)]
  for key in ['norm']+(['stay','cross'] if l!=8 else []):
   for prefix,s in [('wait',side),('open',alt)]:g[prefix+key+str(l)]=d[s+key+str(l)]
 return b.astype(float),pd.DataFrame(g)
