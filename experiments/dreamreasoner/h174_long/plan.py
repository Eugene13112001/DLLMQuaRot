"""Create a CPU-only H175 replay manifest with neither token payloads nor prompts."""
import gzip, hashlib, json, zipfile
from pathlib import Path
import pandas as pd

out=Path('out/h174_long')
out.mkdir(exist_ok=True,parents=True)
file=Path.home()/'Downloads/h144_summary.zip'
assert hashlib.sha256(file.read_bytes()).hexdigest()=='65a0c0f37bf321c9ee31eff3f1010aaaaace6b95257adf63e048a0d6b1d507cc'
with zipfile.ZipFile(file) as z:
    assert z.testzip() is None
    data=[json.loads(line) for line in gzip.decompress(z.read('input/replay64.jsonl.gz')).splitlines()]
    states={a['input_sha']:a for a in data}
    assert len(data)==64 and len(states)==59
    for a in data:
        assert all(a[k]==states[a['input_sha']][k] for k in ('block_ids','prefix_ids','prompt_ids','hidden','uid','position_start'))
    records=[]
    for h,a in sorted(states.items()):
        s=json.loads(z.read('results/'+h+'/state.json'))
        assert s['input_sha']==h and s['status']=='PASS' and not any(s['different_bytes'].values())
        b=a['position_start']-len(a['prompt_ids'])
        assert b==len(a['prefix_ids'])==a['block'] and b>=32
        assert (a['position_start']-a['prefill'])%32==0
        bf=s['predictions']['B']
        common=dict(input_sha=h,uid=a['uid'],pilot=a['pilot_id'],generated=b,cache=a['position_start'],
                    masks=len(a['hidden']),bf_forced=max(bf['probs'])<=.90,bf_unique=bf['ties']==1,
                    bf_top=max(bf['probs']),ages_32=b//32)
        def add(stage,mode,old,k,v):
            records.append(dict(**common,stage=stage,mode=mode,old=old,last_K=k,last_V=v))
        add('A','shared','Z','Z','Z')
        for q in 'QK':
            for old in 'XZ':
                for last in 'XYZ':
                    if old==last=='Z':continue
                    add('A',q,old,last,last)
            for k,v in ['XY','YX','YZ','ZY']:
                add('B',q,'X',k,v)
            # Directly QDQ the entire BF prefix. All is in common attention coordinates.
            for k,v in ['FZ','ZF','FF']:
                add('C',q,'all_direct',k,v)
df=pd.DataFrame(records)
assert not df.duplicated(['input_sha','mode','old','last_K','last_V']).any()
assert len(df)==1475 and (df.groupby('input_sha').size()==25).all()
df.to_csv(out/'h175_manifest.csv',index=False)
a=df[df['mode']=='shared']
print('Planned only',df.stage.value_counts().to_dict(),len(a),a.uid.nunique())
print(a.groupby(pd.cut(a.generated,[0,1024,4096,8192],right=False),observed=True).agg(
    states=('uid','size'),tasks=('uid','nunique'),bf_forced=('bf_forced','sum'),bf_unique=('bf_unique','sum')))
print('BF forced unique',sum(a.bf_forced & a.bf_unique))
