from pathlib import Path
import numpy as np,pandas as pd,os,hashlib
from scipy.stats import t as stud
from regression import holm,save,cell
os.chdir(Path(__file__).parent)
def read(name):
 f=Path('../h148_offline')/name
 assert hashlib.sha256(f.read_bytes()).hexdigest()+'  '+name in (f.parent/'SHA256.txt').read_text().splitlines()
 return pd.read_csv(f,low_memory=False)
a=read('traces.csv');g=read('gates.csv.gz')
a=a[a.primary.eq(1)&~a.grade_conflict.eq(True)&~a.conditional.eq(True)&~a.src.isin(['H82','H94'])&a.native.notna()].copy()
a['wrong']=1-a.native
a['term']=a.native_terminal.fillna(0)>0
assert not a.duplicated(['uid','quant']).any()
g['v']=g.label.isin([1,3]).astype(int)
for k,lo,hi in [('early',32,1024),('mid',1024,4096),('late',4096,8192)]:
 x=g[g.block.between(lo,hi-1)].groupby('tag').v.agg(['mean','size'])
 a=a.join(x.add_prefix(k+'_'),on='tag')
a['loglen']=np.log1p(a.length)
save(a,'native_panel.csv.gz')
def test(x,y,ctrl):
 X=np.column_stack([np.ones(len(x)),x,ctrl]);L=np.linalg.pinv(X)
 assert np.linalg.matrix_rank(X)==X.shape[1]
 b=L@y;h=(L.T*X).sum(1)
 assert h.max()<.99999
 se=np.linalg.norm(L[1,:]*(y-X@b)/(1-h))
 return cell(b[1],se,len(X)-len(b)+1)
out=[];paired=[]
for sample,w in [('late','late'),('mid','mid'),('no_loop','late'),('full','late'),('min5','late'),('H148','late')]:
 z=a.dropna(subset=['early_mean',w+'_mean']).copy()
 if sample=='no_loop':z=z[~z.term]
 if sample=='full':z=z[z.length>=8192]
 if sample=='min5':z=z[(z.early_size>=5)&(z.late_size>=5)]
 if sample=='H148':z=z[z.delta.notna()]
 z['growth']=100*(z[w+'_mean']-z.early_mean)
 z['n0']=np.log1p(z.early_size);z['n1']=np.log1p(z[w+'_size'])
 for q in ['Q','K','Q-K']:
    if q=='Q-K':
        j=z[z['quant']=='Q'].merge(z[z['quant']=='K'],on=['uid','bench'],suffixes=('_Q','_K'),validate='1:1')
        for k in ['wrong','growth','early_mean','n0','n1','loglen']:j[k]=j[k+'_Q']-j[k+'_K']
        v=j[j.wrong.ne(0)]
        diff=v.growth*v.wrong
        paired.append(dict(sample=sample,n=len(j),discordant=len(v),higher_wrong=sum(diff>0),higher_right=sum(diff<0),ties=sum(diff==0),avg_diff=diff.mean(),p=2*stud.sf(abs(diff.mean()/diff.sem()),len(diff)-1)))
    else:j=z[z['quant']==q].copy()
    bench=j.bench.where(j.bench.map(j.bench.value_counts())>=5,j.bench.value_counts().index[0])
    bv=pd.get_dummies(bench,dtype=float,drop_first=True)
    for spec,fs in [('raw',None),('adjusted',['early_mean','n0','n1']),('length',['early_mean','n0','n1','loglen'])]:
        ctrl=np.empty((len(j),0)) if fs is None else np.column_stack([bv,j[fs]])
        r=test(j.growth.values/10,j.wrong.values*100,ctrl)
        row=dict(sample=sample,q=q,spec=spec,n=len(j),**r)
        if q!='Q-K':
            for what,sub in [('right',j[j.native.eq(1)]),('wrong',j[j.native.eq(0)])]:
                row[what]=len(sub);row[what+'_growth']=sub.growth.mean();row[what+'_early']=sub.early_mean.mean()*100;row[what+'_late']=sub[w+'_mean'].mean()*100
        out.append(row)
t=pd.DataFrame(out)
t['holm3']=t.groupby(['sample','spec']).p.transform(holm)
t['holm54']=holm(t.p)
save(t,'native_growth.csv');save(paired,'discordant.csv')
print(t.query('sample=="late"')[['q','spec','n','right','wrong','right_growth','wrong_growth','beta','lo','hi','p','holm3']].round(4).to_string(index=False))
print(pd.DataFrame(paired).round(4).to_string(index=False))
print(t.query('spec=="adjusted"')[['q','sample','beta','p']].round(4).to_string(index=False))
