"""Count repeatability at identical observed input. Logged matches are not fresh executions."""
from pathlib import Path
import pandas as pd,numpy as np,orjson as js,zipfile,hashlib,gzip
D=Path(__file__).resolve().parent
def read(n):return pd.read_csv(D/n,keep_default_na=False,low_memory=False)
def save(t,name):t.to_csv(D/name,index=False,lineterminator='\n')
def load():
    assert not any(js.loads((D/'issues.json').read_bytes()).values())
    inv=read('inventory.csv')
    assert inv.key.is_unique
    g=read('gates.csv.gz').merge(inv.drop(columns=['path','out_sha','sha','prompt_sha']),on='key',validate='m:1')
    assert len(g)==inv.checks.sum() and not g.duplicated(['key','n']).any()
    return inv,g
if __name__=='__main__':
    inv,g=load()
    inv['unique_path']=~inv.duplicated(['platform','mode','ids_sha','path'])
    inv['unique_raw']=~inv.duplicated('sha')
    inv['confirmed']=inv.ready.eq(1)&inv.prompt_proof.isin(['own','runtime','prompt_hash'])
    cov=inv.groupby(['src','mode','platform'],as_index=False).agg(records=('key','size'),steps=('steps','sum'),checks=('checks','sum'),paths=('unique_path','sum'),valid=('valid','sum'),ready=('ready','sum'),confirmed=('confirmed','sum'),complete=('complete','sum'))
    print(cov.to_string(index=False))
    save(cov,'coverage.csv')
    save(inv[~inv.confirmed],'qualified_or_excluded.csv')
    save(inv[inv.duplicated(['platform','mode','ids_sha','path'],keep=False)],'duplicates.csv')
    print('Totals',cov.sum(numeric_only=True).to_dict(),'raw',inv.unique_raw.sum())
    full=g[g.src=='H115'].copy()
    old=pd.read_csv(D.parent/'h116_offline/input/events.csv',keep_default_na=False)
    old['key']='115:'+old.tag
    old['kind']=old.kind.replace({'same':'clean'})
    assert len(full)==len(old)==127987
    assert len(full.merge(old,on=['key','n','state','kind','qpos','bfpos','block','step'],validate='1:1'))==len(full)
    pilot=zipfile.ZipFile(Path.home()/'Downloads/h115.zip')
    lookup=full.set_index(['uid','mode','n','state']).bfhash.to_dict()
    count=0; raw_count=0;check=[]
    for tag,j in js.loads(pilot.read('plan.json'))['jobs'].items():
        raw_count+=int(hashlib.sha256(pilot.read('source/'+tag+'.jsonl.gz')).hexdigest() in set(inv.loc[inv.src=='H115','sha']))
        for line in gzip.decompress(pilot.read('traces/'+tag+'.jsonl.gz')).splitlines():
            v=js.loads(line);count+=1
            r=lookup[j['uid'],j['quant'],v['n'],v['state']]
            assert r==hashlib.sha256(js.dumps([v['bf_tokens'],v['bf_probs']])).hexdigest()
        check.append([tag,j['uid'],j['quant'],count])
    print('Pilot archive',len(check),raw_count,count)
    v=g[g.ready.eq(1)].copy()
    v['hasbf']=v.bfhash.ne('')
    v['has_anchor']=v.capture.eq(1)&v.src.isin(['H64','H82'])&v.key.isin(read('../h140_offline/inventory.csv').key)
    v['tie']=(v.qtie+v.btie)>0
    summ=v.groupby(['src','mode','kind'],as_index=False).agg(rows=('key','size'),distinct=('context','nunique'),with_snapshot=('has_anchor','sum'),ties=('tie','sum'))
    save(summ,'classes.csv')
    print('All inputs',len(v),v.context.nunique(),v[['platform','mode','context']].drop_duplicates().shape[0])
    x=v[v.hasbf].groupby(['platform','context']).agg(rows=('key','size'),sources=('src','nunique'),modes=('mode','nunique'),bf_variants=('bfhash','nunique')).reset_index()
    y=v.groupby(['platform','mode','context']).agg(rows=('key','size'),sources=('src','nunique'),q_variants=('qhash','nunique')).reset_index()
    save(x[x.rows>1],'bf_repeated.csv.gz');save(y[y.rows>1],'k4_repeated.csv.gz')
    print('BF16 repeats across sources',len(x[x.sources>1]),'different',len(x[(x.sources>1)&(x.bf_variants>1)]))
    print('K4 repeats across sources',len(y[y.sources>1]),'different',len(y[(y.sources>1)&(y.q_variants>1)]))
    print('BF16 across modes',len(x[x.modes==2]),'different',len(x[(x.modes==2)&(x.bf_variants>1)]))
    u=v[(v.platform=='H200')&v.hasbf&~v.tie&(v.prior==0)&v.src.isin(['H64','H82','H115'])&v.prompt_proof.isin(['own','runtime'])&(v.masks>=3)].copy()
    u=u.merge(x[['platform','context','bf_variants','modes']],on=['platform','context']).merge(y[['platform','mode','context','q_variants','sources']],on=['platform','mode','context'])
    u=u[(u.q_variants==1)&(u.bf_variants==1)]
    u['band']=np.searchsorted([512,2048,4096],u.block,side='right')
    u['domain']=np.where(u.uid.str.contains('^lcb/|^train/code/'),'code','math')
    u=u.sort_values(['has_anchor','complete','src','key','n'],ascending=[False,False,True,True,True]).drop_duplicates(['mode','context'])
    print('eligible',len(u))
    for label,q in [('anchors',u[u.has_anchor]),('all',u)]:
        print(label,q.groupby(['mode','kind']).uid.nunique())
        for fields in [['uid','kind','band'],['uid','kind'],['context','kind']]:
            print(fields,q.groupby(fields)['mode'].nunique().eq(2).groupby(level=list(range(1,len(fields)))).sum())
    save(u,'eligible.csv.gz')
    print('done')
