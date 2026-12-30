"""Remove copied trajectories and inherited H115 teachers from the agreement audit."""
from compare import *
inv,g=load()
g=g[g.ready==1].merge(inv[['key','path']],on='key',validate='m:1')
print(g.origin.value_counts())
print(g.groupby('mode').agg(rows=('key','size'),contexts=('context','nunique')))
print(g.groupby(['mode','kind']).size())
rows=[]
def check(kind,t,keys,feat):
    counts=t.groupby(keys).agg(paths=('path','nunique'),src=('src','nunique'),variants=(feat,'nunique'),states=('key','size'))
    for filter,sub in [('multi_source',counts[counts.src>1]),('distinct_path_and_source',counts[(counts.src>1)&(counts.paths>1)])]:
        rows.append(dict(channel=kind,subset=filter,groups=len(sub),inconsistent=sum(sub.variants>1)))
for q,t in g.groupby('mode'):
    check('K4V4_'+q,t,['platform','mode','context'],'qhash')
b=g[g.bfhash.ne('')]
check('BF16',b,['platform','context'],'bfhash')
check('BF16_no_inherited',b[(b.src!='H115')|(b.origin=='full')],['platform','context'],'bfhash')
print(pd.DataFrame(rows))
save(pd.DataFrame(rows),'agreement.csv')
print('direct BF',len(b),b.context.nunique())
print('Inputs without either mode BF',g.context.nunique()-b.context.nunique())
print('full counts')
print(inv.groupby('mode').agg(traces=('key','size'),steps=('steps','sum'),checks=('checks','sum'),uids=('uid','nunique')))
print('source',inv.prompt_proof.value_counts())
print('unique modes',inv.drop_duplicates(['platform','mode','ids_sha','path']).groupby('mode').size())
