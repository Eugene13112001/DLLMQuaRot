from pathlib import Path
import pandas as pd,numpy as np,zipfile,json,os,io,hashlib
from tokenizers import Tokenizer
os.chdir(Path(__file__).parent)
D=Path.home()/'Downloads'
Z=zipfile.ZipFile(next((D/'H82A_verified').glob('*.zip')))
R=lambda n:Z.read(next(f for f in Z.namelist() if f.endswith('/'+n)))
base=Path('../h150_offline')
tk=Tokenizer.from_file(str(base/'tokenizer.json'))
f=np.load(base/'tokens.npz');ids=f['ids'];o=f['offset']
T={k:ids[o[i]:o[i+1]].tolist() for i,k in enumerate(f['tags'])}
a=pd.read_csv(base/'per_trace.csv').query('grade').copy()
h=pd.read_csv(io.BytesIO(R('bf16.csv')))
h['uid']=h.ds.replace({'omni201':'omni'})+'/'+h.id
assert h.uid.is_unique
x=a.merge(h[['uid','correct','length','origin','sha']].rename(columns={'length':'bf_len','correct':'bf'}),on='uid',how='left')
b=pd.read_csv('../h148_offline/outcomes.csv')
j=x.merge(b,on='tag')
for c in ['uid','native','bf','bf_len']:
 assert ((j[c+'_x']==j[c+'_y'])|(j[c+'_x'].isna()&j[c+'_y'].isna())).all(),c
x.to_csv('screen.csv',index=False)
x=x[x.bf==1].copy()
x['loss']=1-x.native.astype(int)
P={}
for e in json.loads(R('h45_plan.json')):P['omni/'+str(e['id'])]=[e['prompt'],str(e['gold'])]
for k,e in json.loads(R('omni_plan.json')).items():P['omni/'+str(k)]=[e['problem'],str(e['gold'])]
for e in json.loads(R('math_plan.json')):P['math/'+str(e['id'])]=[e['prompt'],str(e['gold'])]
for k,e in json.loads(R('lcb_plan.json')).items():P['lcb/'+str(k)]=[e['question_content'],'']
bf={}
for p in (D/'dream_aime89_native_bf16_arithmetic_v1').glob('*_bf16_control.json'):
 v=json.loads(p.read_bytes());u='aime/'+str(v['id'])
 if u in set(x.uid) and v['correct'] and len(v['token_ids'])==int(x.loc[x.uid==u,'bf_len'].iloc[0]):bf[u]=v['text']
Path('review').mkdir(exist_ok=True)
g=pd.read_csv(base/'checks.csv.gz')
for r in x.itertuples():
 seq=T[r.tag];txt=tk.decode(seq);name=r.tag
 gold=P.get(r.uid,['',''])[1]
 x.loc[x.tag==name,'gold']=gold
 x.loc[x.tag==name,'has_box']='\\boxed' in txt
 x.loc[x.tag==name,'think_end']='</think>' in txt
 x.loc[x.tag==name,'tail']=txt[-125:]
 if r.loss or r.uid in set(x.loc[x.loss==1,'uid']):
    Path('review/'+name+'.txt').write_text('\n'.join([r.uid,*P.get(r.uid,['','']),txt]),encoding='utf-8')
    if r.uid in bf:Path('review/'+name+'_bf.txt').write_text(bf[r.uid],encoding='utf-8')
x.to_csv('cohort.csv',index=False)
print(x.groupby(['quant','loss']).agg(traces=('tag','size'),gates=('gates','sum'),med=('length','median'),bf=('bf_len','median'),loops=('term','sum'),end=('think_end','sum'),windows=('windows',lambda s:sum(s>0))))
print(len(x),x.uid.nunique(),len(bf))
