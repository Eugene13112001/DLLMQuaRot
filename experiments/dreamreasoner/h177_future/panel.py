"""Build matched windows using the H176 register and original schedules. No ref imputation."""
from pathlib import Path
import numpy as np,pandas as pd
O=Path('out/h177_future');base=O.parent/'h176_after'
read=lambda f:pd.read_csv(f,dtype={'key':str},low_memory=False)
d=read(base/'pairs.csv.gz')
w=read(base/'windows.csv.gz')
g=read(O/'margins.csv.gz')
r=read(O/'revisions.csv.gz')
g['gap']=100*g.gap
g['near']=100*g.close
g['one']=1
g['nearly']=100*g.gap.le(2)
assert (g.near==g.nearly).all()
def blocks(x,fields):
    z=x.groupby(['key','block'])[fields].sum()
    return {k:v.droplevel(0).to_dict('index') for k,v in z.groupby(level=0)}
gs=blocks(g,['gap','near','one'])
rs=blocks(r,['tested','revised'])
kset=set(read(O/'inventory.csv').key)
rows=[]
for a in d.itertuples():
    for source in (['H176','H123A'] if a.source=='H94' else ['H176']):
        sides={}
        for s in 'AB':
            k=getattr(a,s+'key') if source=='H176' else '123a:'+a.fid+'_'+getattr(a,'arm'+s)
            sides[s]=k
        for t in range(1,9):
            b=a.bl+t*32
            if min(a.A_size,a.B_size)<b+32:break
            rec=dict(key=a.key,unit=source,t=t)
            for s,k in sides.items():
                if k not in kset:continue
                for tab,cols in [(gs,['gap','near','one']),(rs,['tested','revised'])]:
                    row=tab.get(k,{}).get(b,{})
                    for col in cols:rec[s+col]=row.get(col,0)
            rows.append(rec)
a=pd.DataFrame(rows)
assert not a.duplicated(['key','unit','t']).any()
a.to_csv(O/'by_block.csv.gz',index=False)
out=[]
for h in [1,2,4,8]:
    b=a[a.t<=h].groupby(['key','unit']).sum(min_count=1).reset_index()
    b=b[b.t==h*(h+1)//2]
    z=b.merge(w[w.window.eq('b'+str(h))],on='key',validate='m:1').merge(d,on='key',validate='m:1')
    z['H']=h
    z=z.copy()
    z['fit']=z.unit.eq('H176')&z.covered.eq(1)
    for s in 'AB':
        z[s+'margin_key']=np.where(z.unit.eq('H176'),z[s+'key'],'123a:'+z.fid+'_'+z['arm'+s])
        z[s+'union']=z[s+'P']+z[s+'T']-z[s+'joint']
        for k in ['union','P','T','actual','joint','mixed','pure','U']:
            z.loc[~z.fit,s+k]=np.nan
            z[s+k+'pct']=100*z[s+k]/z[s+'gate'].replace(0,np.nan)
        for k in ['gap','near']:z[s+k]=z[s+k]/z[s+'one'].replace(0,np.nan)
        z[s+'flip']=100*z[s+'revised']/z[s+'tested'].replace(0,np.nan)
    z=z.copy()
    for k in ['P','T','actual','union','joint','mixed','pure','U','gate','Ppct','Tpct','actualpct','unionpct','gap','near','flip']:
        z['d'+k]=z['B'+k]-z['A'+k]
    z.loc[z.unit.eq('H123A'),['Agate','Bgate','dgate','covered','Aknown','Bknown','Aedit','Bedit','Aborrowed','Bborrowed','Agate_edit','Bgate_edit','diff_tokens','diff_first']]=np.nan
    out.append(z)
z=pd.concat(out,ignore_index=True)
assert not z.duplicated(['key','unit','H']).any()
z['common8']=z.key.isin(z[z.H.eq(8)&z.fit].key)
z['pos8']=z.key.isin(z[z.H.eq(8)&z.unit.eq('H176')&z.dgap.notna()].key)
z['depth']=pd.cut(z.bl,[-1,127,255,511,1023,1e8],labels=['0-127','128-255','256-511','512-1023','1024+'])
z.to_csv(O/'windows.csv.gz',index=False,compression={'method':'gzip','mtime':0,'compresslevel':1})
x=z[z.primary&z.delta.abs().eq(1)&z.unit.eq('H176')]
print(x.groupby(['H','outcome'])[['dunion','dunionpct','dgap','dflip']].agg(['count','mean']).round(3))
print(z[z.unit.eq('H123A')&z.H.eq(8)].groupby(['design','ref','outcome']).dflip.agg(['count','mean']))
print(g.margin.notna().sum(),len(g),len(r))
