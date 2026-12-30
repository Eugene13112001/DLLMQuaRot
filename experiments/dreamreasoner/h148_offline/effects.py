"""Per-task difference in gain, within-grade comparisons and balanced composition."""
from pathlib import Path
import numpy as np,pandas as pd,os
from regression import holm,save,cell
from scipy.stats import binomtest
os.chdir(Path(__file__).parent)
p=pd.read_csv('pairs.csv.gz',dtype={'state':str})
rng=np.random.default_rng(14802)
T=20000
out=[];blocks=[];projs=[]
for sample in ['clean','strict','native_pair','prefix','mid','late','thirds','full_late','late_no_term','late5','thirds_no_term','prefix_no_term']:
 x=p[p[sample]]
 assert x.uid.is_unique
 for bench in ['all']+sorted(x.bench.unique()):
    sub=x if bench=='all' else x[x.bench.eq(bench)]
    for group in ['any','same','different','00','01','10','11']:
        d=sub if group=='any' else sub[sub.native_Q.eq(sub.native_K).eq(group=='same')] if group in ['same','different'] else sub[sub.state.eq(group)]
        n=len(d)
        if not n:continue
        row=dict(sample=sample,bench=bench,group=group,n=n)
        for q in 'QK':
            a,b=d['native_'+q],d['h17_'+q]
            fix=int(((a==0)&(b==1)).sum());loss=int(((a==1)&(b==0)).sum())
            row.update({q+'_'+k:v for k,v in dict(native=int(a.sum()),h17=int(b.sum()),fix=fix,loss=loss,net=fix-loss,gain=100*(fix-loss)/n,
             p_mcnemar=binomtest(fix,fix+loss).pvalue if fix+loss else 1).items()})
        y=d.gap.values*100
        assert np.isclose(y.mean(),row['Q_gain']-row['K_gain'])
        row.update(net_gap=int(d.gap.sum()),gap=y.mean(),nonzero=int((y!=0).sum()))
        if group not in ('01','10') and n>=2 and y.std()>0:row.update(cell(y.mean(),y.std(ddof=1)/np.sqrt(n),n))
        out.append(row)
 # Keep equal-outcome strata shares fixed; average 01 and 10 with equal weights.
 # Nonparametric task bootstrap resamples whole paired records including their state.
 def project(cnt):
    n=cnt.sum(axis=(1,2))
    masses=cnt.sum(axis=2)
    gains=(cnt@np.arange(-2,3))*100
    raw=gains.sum(axis=1)/n
    ac=gains[:,1]/np.maximum(1,masses[:,1]);bc=gains[:,2]/np.maximum(1,masses[:,2])
    comp=(masses[:,1]-masses[:,2])*(ac-bc)/(2*n)
    comp[(masses[:,1]*masses[:,2])==0]=np.nan
    return np.stack([raw,raw-comp,comp],axis=1)
 cnt=pd.crosstab(x.state,x.gap).reindex(index=['00','01','10','11'],columns=np.arange(-2,3),fill_value=0).values
 est=project(cnt[None])[0]
 dist=project(rng.multinomial(len(x),cnt.flatten()/len(x),size=T).reshape(T,4,5))
 for j,metric in enumerate(['raw','balanced','composition']):
    v=dist[:,j];v=v[np.isfinite(v)]
    lo,hi=np.quantile(v,[.025,.975])
    projs.append(dict(sample=sample,n=len(x),metric=metric,estimate=est[j],lo=lo,hi=hi,valid=len(v)))
 for tag,group in x.groupby('state'):
    blocks.append(dict(sample=sample,state=tag,n=len(group),weight=len(group)/len(x),balanced_weight=(len(group) if tag in ['00','11'] else (x.native_Q!=x.native_K).sum()/2)/len(x),gap=group.gap.mean()*100))
z=pd.DataFrame(out)
j=z.bench.eq('all')&z.group.eq('any')&z['sample'].isin(['clean','strict','prefix','mid','late','thirds','native_pair'])
z.loc[j,'holm_gap7']=holm(z.loc[j,'p'])
save(z,'effects.csv');save(blocks,'weights.csv');save(projs,'balance.csv')
print(z[j][['sample','n','Q_fix','Q_loss','K_fix','K_loss','gap','lo','hi','p']].round(4).to_string(index=False))
print(pd.DataFrame(projs).query("sample in ['clean','late']").round(4).to_string(index=False))
