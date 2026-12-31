"""Symmetric fixed horizon for a lexical check of revisiting prior quantities."""
from extract import *
markers=read(165,'markers.csv.gz')
ch={k:np.sort(x.token.to_numpy()) for k,x in markers[markers.tag=='check'].groupby('digest')}
def nums(h,l,r):
    # Only complete multi-digit literals. Decode with one guard token either side.
    l=max(0,l)
    before=view(h,l-1,l);after=view(h,r,r+1)
    center=view(h,l,r)
    return {m.group() for m in re.finditer(r'(?<!\d)[0-9]{2,}(?!\d)',before+center+after)
            if m.start()>=len(before) and m.end()<=len(before)+len(center)}
rows=[]
for r in t.itertuples():
    for anchor,st in [('fork',r.bl+32),('text',r.different)]:
        if st<0:continue
        end=min(r.A_start,r.B_start,meta.at[r.Adig,'draft'],meta.at[r.Bdig,'draft'])
        past=nums(r.A_sha,r.bl-256,r.bl)&nums(r.B_sha,r.bl-256,r.bl)
        for width in [128,512]:
            if end<st+width:continue
            row=dict(key=r.key,uid=r.uid,anchor=anchor,st=st,width=width,past=' '.join(sorted(past)),eligible=int(bool(past)))
            overlap=[]
            for s in 'AB':
                g=getattr(r,s+'dig');h=getattr(r,s+'_sha')
                targets=set()
                ps=[int(p) for p in ch.get(g,[]) if st<=p<st+width]
                for p in ps:targets.update(nums(h,p,min(p+48,st+width))&past)
                overlap.append(targets)
                row[s+'mentions']=' '.join(sorted(targets))
                row[s+'checks']=len(ps)
                row[s+'check']=int(bool(ps))
                row[s+'return']=int(bool(targets)) if past else None
                row[s+'markers']=' '.join(map(str,ps))
            row['same_numbers']=int(overlap[0]==overlap[1])
            rows.append(row)
save(rows,'context.csv.gz')
(O/'context_inputs.json').write_text(json.dumps(manifest,indent=2))
print('check windows',len(rows))
