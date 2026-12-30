from pathlib import Path
import pandas as pd,numpy as np,zipfile,os,gzip,orjson,re,hashlib
from tokenizers import Tokenizer
os.chdir(Path(__file__).parent)
B=Path('../h150_offline');tk=Tokenizer.from_file(str(B/'tokenizer.json'))
f=np.load(B/'tokens.npz');ids=f['ids'];o=f['offset']
T={k:ids[o[i]:o[i+1]].tolist() for i,k in enumerate(f['tags'])}
x=pd.read_csv('cohort.csv');z=zipfile.ZipFile(Path.home()/'Downloads/h115_full.zip')
rx=re.compile(r'(?<![\d.,])(\d{1,6})[ \t]*\+[ \t]*(\d{1,6})[ \t]*=[ \t]*(\d{1,7})(?![\d])',re.ASCII)
records=[];contexts=[]
samples={'ext_00567_Q':31,'ext_00566_K':31,'ext_01036_K':1005,'base_090_Q':575,'base_089_K':447,'base_135_Q':1227,'base_134_K':None,'base_034_K':10169,'ext_00300_Q':80,'ext_00299_K':80}
for ix,r in enumerate(x.itertuples()):
 k=r.tag;t=T[k];text=tk.decode(t,skip_special_tokens=False)
 found=[]
 if r.bench!='lcb':
    for m in rx.finditer(text):
        left=text[:m.start()].rstrip(' \t');right=text[m.end():].lstrip(' \t')
        if left and left[-1] not in '=:;\n([{>$':continue
        if right and right[0] not in '. \n,;:=)]}$\\?!':continue
        if re.match(r'[,.]\d|\\(?:times|cdot|div|pm|frac|choose|over|cdots)',right):continue
        a,b,c=map(int,m.groups())
        if a*b==0:continue
        found.append(m)
 if not found and k not in samples:continue
 commit={};pconf={};bi={}
 for n,line in enumerate(gzip.decompress(z.read('source/'+k+'.jsonl.gz')).splitlines(),1):
    e=orjson.loads(line)
    if type(e)==list:b,s,_,_,c,h,tok,p=e[:8]
    else:b,s,c,h,tok,p=[e[w] for w in ['block','step','chosen','hidden','tokens','probs']]
    if s==1:txt=['·']*32
    for i in c:
        pos=b+i
        if not 0<=pos<len(t):continue
        assert t[pos]==tok[h.index(i)]
        commit[pos]=n;pconf[pos]=p[h.index(i)];bi[pos]=b
        if k in samples:txt[i]=tk.decode([t[pos]])
    if k in samples and (b==samples[k] or (samples[k] is None and b+32>=r.length)):
        contexts.append(dict(tag=k,block=b,n=n,step=s,view=''.join(txt)))
 if not found:continue
 digits=[(pos,tk.decode([v])) for pos,v in enumerate(t) if 15<=v<=24]
 spans=[m.start() for m in re.finditer('[0-9]',text)]
 assert ''.join(text[j] for j in spans)==''.join(c for _,c in digits)
 by=dict(zip(spans,[j for j,_ in digits]))
 for m in found:
    a,b,c=map(int,m.groups());pos=lambda i:[by[k] for k in range(*m.span(i))]
    lhs=pos(1)+pos(2);rhs=pos(3)
    last=max(commit[j] for j in lhs);first=min(commit[j] for j in rhs)
    a0=str(a+b);c0=str(c)
    diff=[i for i in range(len(rhs)) if i>=len(a0) or a0[i]!=c0[i]]
    pivot=rhs[diff[0]] if diff else rhs[0]
    records.append(dict(tag=k,uid=r.uid,bench=r.bench,q=r.quant,loss=r.loss,start=lhs[0],left=a,right=b,stated=c,true=a+b,error=int(c!=a+b),carry=int(any((a//(10**j))%10+(b//(10**j))%10>=10 for j in range(6))),size=len(str(a))+len(str(b)),digits=len(rhs),same_block=int(bi[lhs[0]]==bi[rhs[-1]]),lhs_last=last,rhs_first=first,early=int(first<last),simult=int(first==last),pivot=pivot,pivot_step=commit[pivot],pivot_p=pconf[pivot],context=text[max(0,m.start()-36):m.end()+45].replace('\n',' ')))
df=pd.DataFrame(records);df['first_instance']=~df.duplicated(['tag','left','right'])
df.to_csv('sums.csv',index=False)
pd.DataFrame(contexts).to_csv('steps.csv',index=False)
print(df.groupby(['q','loss','error']).early.agg(['size','sum','mean']))
print(df[df.error==1].drop_duplicates(['tag','left','right']).shape)
print(df.query('error==1 and first_instance').context.head(13).to_string(index=False))
