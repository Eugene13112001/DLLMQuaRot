import json,hashlib,base64,gzip,zlib,pickletools,sys
from pathlib import Path
src,dst=map(Path,sys.argv[1:])
assert hashlib.sha256(src.read_bytes()).hexdigest()=='bb4c364f71921c4495a6ad15abe1a927350b720009f4933e2e71f8af0f6fd1f5'
data=[json.loads(line) for line in src.open('rb')]
assert len(data)==175
tasks=[];counts={}
for level,n in [('easy',5),('medium',15),('hard',10)]:
    pool=[x for x in data if x['platform']=='atcoder' and x['difficulty']==level and not x['starter_code'] and x['question_id'] not in ('abc392_d','abc396_e')]
    pick=sorted(pool,key=lambda x:hashlib.sha256(('H23-v1:'+x['question_id']).encode()).digest())[:n]
    assert len(pick)==n
    tasks.extend(pick)
pilot={x['question_id'] for x in tasks}
assert len(pilot)==30
tasks+=sorted([x for x in data if x['question_id'] not in pilot],key=lambda x:hashlib.sha256(('H23-v6:'+x['question_id']).encode()).digest())
def validate(x):
        q=x['question_id']
        raw=zlib.decompress(base64.b64decode(x['private_test_cases']))
        ops=list(pickletools.genops(raw))
        assert all(op.name in ('PROTO','FRAME','BINUNICODE','SHORT_BINUNICODE','MEMOIZE','STOP') for op,_,_ in ops)
        s,=[v for op,v,_ in ops if op.name.endswith('UNICODE')]
        private=json.loads(s);public=json.loads(x['public_test_cases'])
        assert private and public and all(t['testtype']==('functional' if x['starter_code'] else 'stdin') and isinstance(t['input'],str) and isinstance(t['output'],str) for t in private+public)
        counts[q]=len(private)+len(public)
for x in tasks:validate(x)
assert len(counts)==175 and sum(counts.values())==7000
tasks=[{k:x[k] for k in ('platform','starter_code','question_id','question_title','difficulty','question_content','contest_date')} for x in tasks]
print('LiveCodeBench v6 | 175 tasks | 112 AtCoder + 63 LeetCode | 7000 tests')
for name,obj in [('tasks.json',tasks),('test_counts.json',counts)]:
    f=dst/name;b=json.dumps(obj,ensure_ascii=False).encode()
    if f.exists():assert f.read_bytes()==b
    else:
        t=f.with_suffix('.tmp');t.write_bytes(b);t.replace(f)
