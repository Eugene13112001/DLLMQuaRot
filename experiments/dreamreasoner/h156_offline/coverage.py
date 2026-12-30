from common import *
sys.path.insert(0,str(D.parent/'h144_offline'))
import inventory as inv
tok=inv.tok
c=pd.read_csv(src(155,'cases.csv'),dtype=str,keep_default_na=False)
c.insert(0,'row',np.arange(len(c)))
a=get(src(155,'inventory.csv')).set_index('key')
h=get(src(154,'inventory.csv'))
v=get(src(144,'inventory.csv')).set_index('key')
dep=get(src(155,'dependence.csv'))
assert list(zip(c.key,c.n.astype(int)))==list(zip(dep.key,dep.n))
keys=set()
for k in c.key.unique():
 dig=a.at[k,'sha'];keys.add(k if k in v.index and v.at[k,'sha']==dig else '115:'+k)
lookup={inv.iv[k]['sha']:k for k in keys}
assert len(lookup)==len(keys)
col=defaultdict(list)
for r in c.itertuples():col[lookup[a.at[r.key,'sha']]].append(r)
candidate=h[h.uid.isin(c.uid)]
want=set(col)|set(candidate.key)
match=defaultdict(list);past=defaultdict(list)
tape={};seen=set();rows=[];total=0
def digest(ph,b,vals,h):
 return sha(js.dumps([ph,b,vals[:b],[inv.MASK if j in h else vals[b+j] for j in range(32)]]))
def text(token):return tok.decode([token],skip_special_tokens=False)
for k,raw in inv.rawstream(want):
 if k not in want or k in seen:continue
 seen.add(k)
 item=v.loc[k]
 assert sha(raw)==item.sha
 prompt,proof,ph=inv.prompt(k)
 assert len(prompt)>0 and sha(js.dumps(prompt))==item.ids_sha
 uid=item.uid;mode=item['mode']
 sample=defaultdict(list)
 for r in col.get(k,[]):sample[int(r.n)].append(r)
 need=k in set(candidate.key)
 vals=[-1]*(int(item.output_length)+64)
 history=[]
 for n,z in enumerate(inv.lines(raw),1):
  b,s,q,chosen,hidden,t,p,w,bt,bp=inv.unpack(z)
  cap=z.get('capture') if isinstance(z,dict) else None
  j=z.get('h64_index') if isinstance(z,dict) else None
  has=bool(cap) or j is not None
  positions=cap['positions'] if cap else list(range(32)) if j is not None else []
  if b>=0 and (n in sample or (need and has)):
   assert (len(prompt)+b)%32==0 and set(hidden)=={j for j in range(32) if vals[b+j]<0}
   state=digest(item.ids_sha,b,vals,hidden)
   block=[vals[b+i] if i not in hidden else inv.MASK for i in range(32)]
   if need and has:
    total+=1
    entry=(k,n,positions,hidden,t,p,tuple(vals[b:b+32]),state)
    match[uid,mode,state].append(entry)
    past[uid,mode,b,sha(js.dumps(vals[:b])),item.ids_sha].append(entry)
  for r in sample.get(n,[]):
   L,R=int(r.L),int(r.R)
   left=hidden.index(L);right=hidden.index(R)
   assert b==int(r.b) and uid==r.uid and mode==r.mode
   assert text(t[left])==r.operand and text(t[right])==r.prior
   assert np.allclose([p[left],p[right]],[float(r.p_left),float(r.p)],atol=1e-8,rtol=0)
   assert chosen==([L] if r.first=='left' else [R])
   assert min(vals[:b])>=0
   visible=''.join('·' if j in hidden else text(vals[b+j]) for j in range(32))
   assert visible==r.visible
   rec=dict(row=r.row,key=r.key,canonical=k,uid=uid,mode=mode,n=n,step=s,block=b,L=L,R=R,source=r.trace,sha=item.sha,prompt_proof=proof,prompt_id_sha=item.ids_sha,
    platform=item.platform,identity=state,prefix_sha=sha(js.dumps(vals[:b])),capture=has,orig_L=L in positions,orig_R=R in positions,has_file=need,prior_shots=0,
    pL=p[left],pR=p[right],masks=len(hidden),margin=abs(p[left]-p[right]),rankL=1+sum(x>p[left] for x in p),rankR=1+sum(x>p[right] for x in p),
    pair_probability_sha=sha(js.dumps([hidden,t,p])),history_sha=sha(js.dumps(history)))
   rows.append(rec)
   tape[r.row]=dict(row=r.row,uid=uid,mode=mode,platform=item.platform,key=k,n=n,step=s,block=b,identity=state,prompt_proof=proof,prompt_ids=prompt,
      prefix=vals[:b],masked=block,hidden=hidden,tokens=t,probs=p,positions=[L,R],history=history.copy(),source_sha=item.sha)
  for i,val in zip(chosen,w):vals[b+i]=val
  if sample:history.append([b,s,chosen,w])
 assert n==item.steps
assert seen==want,(len(seen),want-seen)
assert set(tape)==set(range(366))
found=[];near=[]
for r in rows:
 targets=[r['L'],r['R']]
 sig=r['uid'],r['mode'],r['identity']
 for k,n,pos,hid,ts,ps,_,_ in match[sig]:
  found.append(dict(row=r['row'],key=k,n=n,L=targets[0] in pos,R=targets[1] in pos,probs_match=sha(js.dumps([hid,ts,ps]))==r['pair_probability_sha']))
 inputs=tape[r['row']]
 for k,n,pos,hid,ts,ps,vs,st in past[r['uid'],r['mode'],r['block'],r['prefix_sha'],r['prompt_id_sha']]:
  if st==r['identity'] or not set(inputs['hidden'])<set(hid):continue
  if any(t>=0 and t!=inputs['masked'][i] for i,t in enumerate(vs)):continue
  near.append(dict(row=r['row'],key=k,n=n,L=targets[0] in pos,R=targets[1] in pos,same_trace=k==r['canonical'],gap=len(hid)-len(inputs['hidden'])))
  r['prior_shots']+=1
 r['both']=any(e['L'] and e['R'] and e['probs_match'] and e['row']==r['row'] for e in found)
 r['status']='pair' if r['both'] else 'indexed_capture_without_file' if r['capture'] and not r['has_file'] else 'capture_missing_position' if r['capture'] else 'step_not_captured' if r['has_file'] else 'no_step_and_no_file'
o=pd.DataFrame(rows).sort_values('row')
save(o,'coverage.csv')
save(pd.DataFrame(found,columns='row key n L R probs_match'.split()),'exact_hits.csv')
save(pd.DataFrame(near,columns='row key n L R same_trace gap'.split()),'earlier_hits.csv')
with gzip.open('inputs.jsonl.gz','wb',compresslevel=3) as f:
 for i in sorted(tape):f.write(js.dumps(tape[i])+b'\n')
save(o.groupby(['mode','source','status']).agg(n=('row','size'),tasks=('uid','nunique'),states=('identity','nunique')).reset_index(),'sources.csv')
Path('sources.json').write_text(json.dumps(dict(refs=refs,checked=len(seen),candidate_traces=len(candidate),compared_steps=total,uid=c.uid.nunique()),indent=2))
print('Checked',len(seen),'traces,',len(candidate),'activation files indexed,',total,'timestamps')
print(o.groupby(['mode','status']).size())
print('Exact',len(found),'past',len(near),'contexts',o.identity.nunique(),o.groupby(['identity','mode']).ngroups)
print(o.groupby(['mode','prompt_proof']).size())
