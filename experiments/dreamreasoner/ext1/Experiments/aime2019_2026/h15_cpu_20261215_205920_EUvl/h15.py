import csv,gzip,json,sys,hashlib
from pathlib import Path
import numpy as np

D=Path(__file__).resolve().parent
R=Path(sys.argv[1])
ids=[i for i in [*range(60,90),*range(2005,2065)] if i!=62]

def sigmoid(x):
    return 1/(1+np.exp(-np.clip(x,-35,35)))

def ap(y,p):
    k=np.argsort(-p)
    j=np.r_[np.flatnonzero(np.diff(p[k])),len(k)-1]
    c=y[k].cumsum()[j]
    return np.diff(np.r_[0,c])@(c/(j+1))/max(1,c[-1])

def save(name,rows):
    with (D/name).open('w',newline='') as f:
        csv.writer(f).writerows(rows)

manifest=[['method','id','trace','sha256','eligible']]
summary=[['method','target','n','base','AP_gap','AP_now','AP_hist','delta']]
details=[['method','id','target','n','positives','AP_gap','AP_now','AP_hist']]

for m in ['dllm_kvq_k4v4','qumix_k4v4']:
    rows=[]
    for i in ids:
        f=R/f'{i}_{m}_bf_rank.jsonl.gz'
        start=len(rows)
        old=None

        with gzip.open(f) as z:
            for line in z:
                b,s,q,_,ch,h,t,p,_,_=json.loads(line)

                if old!=b:
                    prev={}

                if len(q)==1 and len(h)>1 and max(p)<=.6:
                    a=h.index(q[0])
                    j=min(
                        (k for k in range(len(h)) if k!=a),
                        key=lambda k:(-p[k],h[k])
                    )
                    assert len(ch)==1 and p[a]==max(p)

                    g=p[a]-p[j]
                    third=max(
                        (v for k,v in enumerate(p)
                         if k not in (a,j)),default=0
                    )

                    x=[
                        g,min(g,.04),g==0,
                        p[a],p[j]-third,
                        len(h),s,
                        abs(h[a]-h[j]),
                        h[a]<h[j],
                        t[a]==t[j]
                    ]

                    hist=[bool(prev)]
                    for k in (a,j):
                        u,v=prev.get(h[k],(t[k],p[k]))
                        hist.extend([
                            u!=t[k],
                            p[k]-v,
                            abs(p[k]-v)
                        ])

                    rows.append([
                        i,b,s,h[a],h[j],ch[0],
                        *x,*hist
                    ])

                prev=dict(zip(h,zip(t,p)))
                old=b

        manifest.append([
            m,i,str(f),
            hashlib.sha256(f.read_bytes()).hexdigest(),
            len(rows)-start
        ])

        if len(manifest)%10==1:
            print(m,i,'passes',len(rows),flush=True)

    A=np.asarray(rows,float)
    I=A[:,0].astype(int)
    year=np.where(I<90,2024,np.where(I<2035,2025,2026))
    X=A[:,6:]

    out={'rows':A,'year':year}

    print('\n'+'='*65)
    print(m)
    print('Eligible passes:',len(A))
    print('='*65)

    for target,y in [
        ('switch',A[:,3]!=A[:,5]),
        ('second',A[:,4]==A[:,5])
    ]:
        P=[-X[:,0]]

        for width in [10,X.shape[1]]:
            p=np.zeros(len(y))

            for yr in np.unique(year):
                tr=year!=yr
                v=X[:,:width]

                mu=v[tr].mean(0)
                sd=v[tr].std(0)+1e-8

                Z=np.column_stack([
                    np.ones(len(y)),
                    (v-mu)/sd
                ])

                B=Z[tr]
                w=np.zeros(width+1)

                for _ in range(15):
                    a=sigmoid(B@w)
                    H=B.T@(B*(a*(1-a))[:,None])+np.eye(len(w))
                    step=np.linalg.solve(
                        H,B.T@(a-y[tr])+w
                    )
                    w-=step
                    if max(abs(step))<1e-7:
                        break

                p[~tr]=sigmoid(Z[~tr]@w)
                out[f'{target}_{width}_{yr}']=np.r_[w,mu,sd]

            P.append(p)

        out[target]=np.array(P)
        scores=[ap(y,p) for p in P]

        summary.append([
            m,target,len(y),y.mean(),
            *scores,scores[2]-scores[0]
        ])

        print(
            m,target,len(y),
            'base %.4f AP gap %.4f now %.4f history %.4f'
            %(y.mean(),*scores)
        )

        for i in ids:
            k=I==i
            details.append([
                m,i,target,k.sum(),y[k].sum(),
                *[ap(y[k],p[k]) if y[k].any() else ''
                  for p in P]
            ])

        if target=='second':
            for threshold in [.4,.5,.6]:
                k=P[-1]>=threshold
                print(
                    'threshold',threshold,
                    'events',k.sum(),
                    'IDs',len(set(I[k])),
                    'second',y[k].sum(),
                    'stay',(A[k,3]==A[k,5]).sum(),
                    'other',((A[k,3]!=A[k,5])&~y[k]).sum()
                )

    np.savez_compressed(D/(m+'.npz'),**out)

save('manifest.csv',manifest)
save('summary.csv',summary)
save('per_id.csv',details)

print('\nFinished')
print('Traces:',len(manifest)-1)
print('Results:',D)
