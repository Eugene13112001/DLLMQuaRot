from extract import *
import scipy,platform
o=pd.read_csv('orders.csv',dtype=str,keep_default_na=False)
h=defaultdict(list)
for i,r in o.iterrows():h[r.key].append(i)
for part in ['native','edits']:
 for k,u,q,s,blocks,checks in lines(part+'.jsonl.gz'):
  if k not in h:continue
  by={b:i for i,(b,_,_) in enumerate(blocks)}
  for i in h[k]:
   r=o.loc[i];j=by[int(r.b)]
   a,b=map(int,[r.L,r.R]);n=int(r.n)
   _,ids,ts=blocks[j]
   assert ts[a if r['first']=='left' else b]==n
   assert dec(ids[a])==r.operand_end and dec(ids[b])==r.written
   o.at[i,'final_text']=tk.decode([i for i in ids if i>=0],skip_special_tokens=False)
   o.at[i,'following']=string(blocks[j+1][1]) if j+1<len(blocks) else ''
   o.at[i,'next4']=tk.decode([t for _,ids2,_ in blocks[j+1:j+5] for t in ids2 if t>=0],skip_special_tokens=False)
   o.at[i,'wait']=str(abs(ts[a]-ts[b]))
   o.at[i,'trace']=s
   for nn,_,_,_,kind,x,f,*_ in checks:
    if nn==n:
     o.at[i,'K4']=str(x);o.at[i,'BF16']=str(f)
for k in ['prior','post','written']:o['match_'+k]=o[k]==o.truth
o['stable_operand']=o.operand==o.operand_end
o['near']=abs(o.p.astype(float)-o.p_left.astype(float))<=.02
o['unique_expression']=~o.duplicated(['uid','mode','pattern','operand','first'])
save(o,'cases.csv')
save(o.groupby(['first','mode','end','stable_operand'])[['match_prior','match_post','match_written']].sum().join(o.groupby(['first','mode','end','stable_operand']).size().rename('n')).reset_index(),'order_counts.csv')
print(o[o.kind=='Pure'][['pattern','K4','BF16','final_text','following','wait']].values)
print(o[(o['first']=='right')&~o.match_prior&o.stable_operand][['uid','final_text','following']].apply(lambda t:[t.uid,t.final_text[-24:],t.following[:13]],axis=1).to_list())
print(o.groupby(['first','near']).match_prior.agg(['sum','size']))
print(o[(o['first']=='left')&o.near].delta.value_counts())
Path('versions.json').write_text(json.dumps(dict(python=platform.python_version(),scipy=scipy.__version__,pandas=pd.__version__,numpy=np.__version__,orjson=js.__version__),indent=2))
