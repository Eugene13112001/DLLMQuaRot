"""Find informative, already complete one-shot contrasts. Grades are optional."""
from pathlib import Path
import pandas as pd,numpy as np
O=Path('out/h180_offline')
a=pd.read_csv(O/'states.csv.gz',usecols='index key n src uid mode block kind panel level A B C D'.split())
u=pd.read_csv(O/'actions_index.csv.gz',usecols=['ready','donor','action'])
iv=pd.read_csv(O/'inventory.csv').set_index('key')
m=pd.read_csv('out/h160_offline/catalog.csv')
assert m.sha.is_unique
grade=m[m.ambiguous==0].set_index('sha').grade
a=a[(a.panel=='main')&(a.level>1)].copy()
for c in 'ABCD':
    a[c+'key']=u.donor.values[a[c]]
    a[c+'grade']=a[c+'key'].map(iv.sha).map(grade)
a=a.dropna(subset=[c+'key' for c in 'ABCD'])
assert len(a)==44 and a.kind.eq('Pure').all()
a['same_text']=a.Akey.map(iv.out_sha)==a.Bkey.map(iv.out_sha)
a.to_csv(O/'ready_pure.csv',index=False)
print('states, tasks, same ids, grades',len(a),a.uid.nunique(),a.same_text.sum(),a[['Agrade','Bgrade']].notna().all(axis=1).sum())
print(a.groupby(['mode','src']).size())
