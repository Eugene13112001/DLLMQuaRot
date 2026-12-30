"""Conservative sensitivity to counting every test in the H141 tables as a single family."""
from common import *
rows=[]
for file in sorted(D.glob('*_tests.csv')):
 t=pd.read_csv(file).dropna(subset=['p'])
 rows.append(t.assign(table=file.name,line=t.index+2,section=t.family,family='global',section_holm=t.holm))
d=holm(pd.concat(rows,ignore_index=True)).rename(columns={'holm':'global_holm'})
save(d,'multiplicity.csv')
print(len(d),d.global_holm.lt(.05).sum())
print(d[(d.table=='fork_tests.csv')&(d.cohort=='leader')&(d.contrast.isin(['first_flip','Mixed-Pure']))&(((d.metric=='third')&(d.kind=='Pure'))|((d.kind=='both')&(d.metric=='local')))][['mode','contrast','p','section_holm','global_holm']])
