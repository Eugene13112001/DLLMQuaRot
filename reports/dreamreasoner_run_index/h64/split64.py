import json,sys,hashlib,unicodedata,re,csv,os,collections
from pathlib import Path
D,B,T,O=map(Path,sys.argv[1:5])
def read(f):return json.loads(f.read_bytes())
def sha(b):return hashlib.sha256(b).hexdigest()
def norm(s):return ''.join(re.findall(r'\w+',unicodedata.normalize('NFKC',s).casefold()))
def fp(s):return {s[i:i+10] for i in range(0,len(s)-9)}
def build(omni,meta,pilot,lcb,aime,math):
 assert len(lcb)==175 and len(math)==500 and len(aime)==90 and len(pilot)==30
 assert len(meta)==len(omni)==4428
 tests=set(int(i) for i in pilot)
 held={int(x['line']) for x in meta if x['first_line']==x['line'] and x['integer']=='1' and float(x['difficulty'])>=6}
 assert len(held)==201
 tests.update(held)
 pool=dict(code=[],math=[],omni=[])
 for f in sorted(D.glob('*_*.parquet.json')):
  typ=f.name.split('_')[0]
  for i,x in enumerate(read(f)):
   if typ=='math':
    if x['level'] not in ['Level 4','Level 5']:continue
    s=x['problem'];level=x['level']
   else:
    level=x['cf_rating'] or 0
    if level<1500:continue
    s=x['description']
   if 60<=len(s)<=8000:pool[typ].append((s,level,f.name+'#'+str(i)))
 for j,r in enumerate(meta,1):
  if j in tests or int(r['first_line'])!=j or r['aime_matches'] or float(r['difficulty'])<6:continue
  s=omni[j-1]['problem']
  assert sha(s.encode())==r['problem_sha256']
  if 60<=len(s)<=8000:pool['omni'].append((s,float(r['difficulty']),str(j)))
 saved=[];index=collections.defaultdict(list);reject=[];plan=[];refs=[]
 def add(s,k,test=False):
  v=norm(s);a=fp(v)
  if not test:
   votes=collections.Counter(j for w in a for j in index.get(w,()))
   for j,c in votes.items():
    u,n,name=saved[j]
    if v in u or u in v or c>=.72*min(len(a),n):
     reject.append([k,name,c]);return False
  for w in a:index[w].append(len(saved))
  saved.append((v,len(a),k))
  if test:refs.append([k,sha(s.encode())])
  return True
 for i in tests:add(omni[i-1]['problem'],'omni/'+str(i),True)
 for i,s in enumerate(aime):add(s,'aime/'+str(i),True)
 for i,x in enumerate(math):add(x['problem'],'math/'+str(i),True)
 for x in lcb:add(x['question_content'],'lcb/'+str(x['question_id']),True)
 for ds,total in [('math',200),('omni',300),('code',500)]:
  n=0
  for s,l,k in sorted(pool[ds],key=lambda t:sha(('H64v1'+t[0]).encode())):
   if not add(s,ds+'/'+k):continue
   plan.append(dict(ds=ds,uid=ds+str(n).zfill(3),source=k,level=l,problem=s,split='val' if n%10==9 else 'train',pilot=n<total//10))
   n+=1
   if n==total:break
  print(ds,n,'/',total,flush=True)
  assert n==total,(ds,n)
 return dict(plan=sorted(plan,key=lambda j:sha(('H64order'+j['uid']).encode())),reject=reject,holdouts=refs)
if __name__=='__main__':
 U=B/'omni_math_cpu_v1/run_20261220_082447_ksOEgB'
 lcb=next(x/'dream_h23_lcb_v6_175_k4v4_24576_v1/tasks.json' for x in [B,T] if (x/'dream_h23_lcb_v6_175_k4v4_24576_v1/tasks.json').is_file())
 args=[list(map(json.loads,(U/'test.jsonl').read_bytes().splitlines())),list(csv.DictReader((U/'by_problem.csv').open(encoding='utf-8-sig'))),read(B/'dream_omni30_k4v4_h17_h21_24576_v1/plan.json'),read(lcb),[read(B/f'dream_kvq4_trace_dreamreasoner_aime90_v1/kvq_{i}.json')['meta']['prompt'] for i in [*range(60,90),*range(2005,2065)]],read(B/'dream_qumix_k4v4_math500_native_b32_t09_g16384_v1/math500.json')]
 out=build(*args)
 for k in ['holdouts','reject','plan']:
  b=json.dumps(out[k],ensure_ascii=False,sort_keys=True).encode()
  f=O/(k+'.json');tmp=O/(k+'.new')
  if f.exists():assert b==f.read_bytes()
  else:tmp.write_bytes(b);tmp.replace(f)
