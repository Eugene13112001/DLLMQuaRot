"""Count distinct committed prefixes if immutable checkpoints can be shared."""
from audit import *
def main():
    calls={}
    for source,file,member in [('180AB','h180_ab','input/jobs.jsonl.gz'),('144','h144_summary','input/replay64.jsonl.gz')]:
        with zipfile.ZipFile(DL/(file+'.zip')) as z:
            calls[source]=load_lines(z.read(member))
    calls['168']=j.loads(gzip.open('out/h168_diagnostics/jobs.json.gz','rb').read())
    calls['180C']=load_lines((W/'pilot_replay.jsonl.gz').read_bytes())
    # One branch per exact prefix. Never share outputs from a different prompt boundary.
    seen={}
    out=[]
    for src,jobs in calls.items():
        seen[src]={m:set() for m in 'QKB'}
        for d in jobs:
            pilot=src=='180C'
            p,c,b=[d[k if pilot else k+'_ids'] for k in ('prompt','prefix','block')]
            if not pilot and b.count(d['mask_id'])<2:continue
            n=len(p)
            pre=n//32*32
            stream=p+c
            assert len(stream)%32==0
            h=hashlib.sha256(j.dumps([p,d.get('mask_id',b[d['mask'][0]] if pilot else None)]))
            prefix=[]
            for start in range(max(pre,32),len(stream)+1,32):
                h.update(j.dumps(stream[max(pre,start-32):start]))
                prefix.append(h.digest())
            for m in ('QKB' if src in ['144','180AB'] else d['mode']+'B'):
                seen[src][m].update(prefix)
    for name in [*seen,'union','union+C']:
        groups=[k for k in seen if k!='180C' or name=='union+C'] if name.startswith('union') else [name]
        n={m:len(set.union(*(seen[k][m] for k in groups))) for m in 'QKB'}
        out.append(dict(sample=name,BF=n['B'],QuMix=n['Q'],KVQ=n['K'],probes=n['K'],
                        observed=sum(n.values())+n['K'],crossed=4*n['B']))
    t=pd.DataFrame(out)
    print(t)
    t.to_csv(O/'prefix_sharing.csv',index=False)
if __name__=='__main__':main()
