import hashlib,gzip,sys,json
from pathlib import Path
from collections import Counter

def sha(b):
    return hashlib.sha256(b).hexdigest()

def validate(root,remote=False):
    for k,h in json.loads((root/'manifest.json').read_bytes()).items():
        assert sha((root/k).read_bytes())==h,k
    jobs=json.loads(gzip.decompress((root/'input/jobs.json.gz').read_bytes()))
    assert [a['id'] for a in jobs]==[f'{i:02d}{role}' for i in range(44) for role in 'EC']
    assert Counter(a['mode'] for a in jobs)==dict(Q=46,K=42)
    for a in jobs:
        s=a['position_start']
        assert s%32==0 and len(a['prompt_ids'])==a['true_prompt_length']
        assert s==len(a['prompt_ids'])+len(a['prefix_ids']) and s>0
        assert not {151643,151645,151669}.intersection(a['prefix_ids'])
        assert a['mask_id']==151669 and len(a['block_ids'])==len(a['ids'])==len(a['times'])==32
        j=a['index']
        assert a['times'][j]==a['step'] and a['block_ids'][j]==151669
        assert a['ids'][j]==a['written_digit']+15 and j not in a['operands']
        assert (a['written_digit']!=a['target_digit'])==(a['role']=='E')
        assert a['uid']==jobs[a['case']*2]['uid'] and a['mode']==jobs[a['case']*2]['mode']
        assert all(0<=i<s for group in a['hits'] for i in group)
        if remote and a['original'] is None:
            assert a['source']=='Rank' and Path(a['key']).name==a['key']
            raw=(root.parent/'dream_aime90_bf_rank_k4v4_v1'/(a['key']+'.jsonl.gz')).read_bytes()
            assert sha(raw)==a['sha'],a['key']
            for row in map(json.loads,gzip.decompress(raw).splitlines()):
                if row[0]==len(a['prefix_ids']) and j in row[4]:
                    c,h,t,p=row[4:8]
                    a['original']=[h,t,p,c,[t[h.index(i)] for i in c]]
                    break
            assert a['original'] is not None
        if a['original']:
            h,t,p,c,w=a['original']
            assert h==[i for i,x in enumerate(a['block_ids']) if x==151669]
            assert sorted(c)==[i for i,u in enumerate(a['times']) if u==a['step']]
            assert w==[a['ids'][i] for i in c] and len(t)==len(p)==len(h)
    print('H168 44 errors + 44 controls | Q 46 K 42 | archived forecasts',sum(bool(a['original']) for a in jobs))
    return jobs

if __name__=='__main__':
    validate(Path(sys.argv[1]))
