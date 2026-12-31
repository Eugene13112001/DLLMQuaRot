"""State selection for a joint A/B replay. Never inspect final grades."""
from pathlib import Path
import pandas as pd,numpy as np,hashlib,json
O=Path('out/h180_offline')
iv=pd.read_csv('out/h144_offline/inventory.csv').set_index('key')
a=pd.read_csv('out/h172_offline/H115.csv.gz',usecols='key n state uid mode block masks step g bg qmax bmax'.split())
a=a[(a.g>0)&(a.bg>0)&(a.qmax<=.90)&(a.bmax<=.90)&(a.block>=32)]
a['depth']=np.searchsorted([1024,4096,8192,16384],a.block,side='right')
a['distance']=abs(a.block-np.array([512,2560,6144,12288,20480])[a.depth])
a['pick']=[hashlib.sha256(('180AB|'+v).encode()).hexdigest() for v in a.state]
a['source_sha']=a.key.map(iv.sha)
a['ids_sha']=a.key.map(iv.ids_sha)
a['prompt_n']=a.key.map(iv.prompt_n)
a['from_both']=a.groupby(['uid','depth','ids_sha'])['mode'].transform('nunique')==2
s=a.sort_values(['distance','pick']).drop_duplicates(['uid','depth']).sort_values(['uid','depth'])
assert (s.prompt_n+s.block).mod(32).eq(0).all()
s['balanced']=s.groupby('uid').depth.transform('nunique').eq(5)
s['fold']=s.uid.map(lambda x:int(hashlib.sha256(('172:'+x).encode()).hexdigest()[:10],16)%5)
s['domain']=s.uid.str.split('/').str[0]
s['pilot']=False
for _,g in s.groupby(['domain','depth']):
    s.loc[g.nsmallest(2,'distance').index,'pilot']=True
s=s.drop(columns=['qmax','bmax','g','bg'])
s.to_csv(O/'AB_contexts.csv',index=False)
base=[('BF','ZZ','ZZ')]
for mode in ['Q','K']:
    base.extend((mode,old,last) for old,last in [('XZ','XZ'),('ZX','ZX'),('XX','XX'),('XX','ZZ'),('ZZ','XX'),
                                               ('XX','YY'),('ZZ','YY'),('XX','YX'),('XX','XY')])
grid=pd.DataFrame(base,columns=['quant','old_KV','recent_KV'])
grid.to_csv(O/'AB_grid.csv',index=False)
s[['key','n','uid','depth','pilot']].merge(grid,how='cross').to_csv(O/'AB_queue.csv.gz',index=False)
print('contexts, UID, pilot, balanced, evaluations',len(s),s.uid.nunique(),int(s.pilot.sum()),s[s.balanced].uid.nunique(),len(s)*len(grid))
print(pd.crosstab(s.domain,s.depth))
p=json.loads(Path('out/h144_offline/protocol.json').read_text())
p={k:v for k,v in p.items() if k in ('revision','model','tokenizer_sha','calibration_sha','block','cap','temperature','threshold','mask_id','torch','transformers')}
p.update(seed=180,old='all KV slots except latest 32',recent='last 32 committed cache slots',
    X='dequantized native',Y='raw native before quantization',Z='independent BF16 on identical prefix',
    thresholds=[.01,.03,.1,.3,1.],depth=[0,1024,4096,8192,16384,24576],
    arms=dict(A='q:K4',B='bf:K4',C='q:BF',D='bf:BF'),tail='native K4/V4 only after one forced decision')
(O/'protocol.json').write_text(json.dumps(p,indent=2))
