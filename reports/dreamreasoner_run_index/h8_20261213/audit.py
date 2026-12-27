import ast,orjson
from stats import *
cache={}
for r in p.itertuples():
 cache[r.id,r.method]=[orjson.loads(open(str(f).replace('.jsonl.gz','.json'),'rb').read())['token_ids'] for f in [r.qtrace,r.rtrace]]
def test(r):
 a,b=cache[r.id,r.method]
 return int(all(i<min(len(a),len(b)) and a[i]==b[i] for i,*_ in ast.literal_eval(r.defer)))
e['kept']=e.apply(test,axis=1)
e['eligible']=e.n.gt(0)
e['isolated']=e.next_swap.eq(99)
e['persistent_near']=e.set_index(J).index.isin(n.query('dist==1 and persist==1').set_index(J).index)
e.to_csv('audit.csv',index=False)
for x in [e,e.query('same==1 and kept==1'),e.query('same==1 and retained==1'),e.query('same==1 and retained==1 and isolated==1'),e.query('event==1')]:
 print(len(x),x[['eligible','anyflip','anypersist','persistent_near','direct']].sum().tolist(),x.query('anypersist==1').groupby('effect').size().to_dict())
print(e.query('same==1 and retained==1 and anypersist==1')[K+['event','next_swap','t','first_diff','b']].to_string(index=False))
print(e.query('same==1 and kept==1 and anypersist==1 and effect!=0')[K+['event','defer','advance','qtext','rtext']].to_string(index=False)[:950])
print(e.query('n>0').groupby('effect')[['anyflip','anypersist']].agg(['size','sum']))
print(e.query('event==1 and n>0').groupby('effect')[['anyflip','anypersist']].agg(['size','sum']))
print(e.query('same==1 and retained==1 and n>0').groupby('method')[['anyflip','anypersist']].agg(['size','sum']))
print(e.query('same==1 and kept==1 and n>0').groupby('method')[['anyflip','anypersist']].agg(['size','sum']))
print(e.query('first_block_event==1 and df==1').first_in_rem.sum())
