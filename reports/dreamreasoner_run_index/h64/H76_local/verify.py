exec(open('run.py').read().split("rng=np.random")[0])
import gzip
z=zipfile.ZipFile(Path.home()/'Downloads/h35.zip')
i=0;ok=[]
for t in T:
 n=0
 with gzip.GzipFile(fileobj=z.open(t['key']+'.jsonl.gz')) as stream:
  for line in stream:
   x=json.loads(line)
   if not x['gate']:continue
   e=E[i];assert x['block']==P[i] and x['n']==int(e['step']) and x['step']==int(e['within'])
   assert x['swap']==swap[i] and x['margin']==margin[i]
   assert int(x['chosen']==x['bf_rank'])-int(x['q']==x['bf_rank'])==y[i]
   if swap[i]:assert pure[i]==int(all(x['tokens'][x['hidden'].index(v)]==x['bf_tokens'][x['hidden'].index(v)] for v in x['q']+x['chosen']))
   n+=1;i+=1
 assert n==int(t['checks']);ok.append(dict(key=t['key'],checks=n,ok=1))
assert i==31138
save('verified',ok);print('verified',i)
