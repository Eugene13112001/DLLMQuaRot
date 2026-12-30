"""One streaming pass per physical trajectory. Stored state fingerprints include prompt IDs."""
from inventory import *
import traceback,time
def scan(key,raw,write):
    r=iv[key];src=r['src'];uid=r['uid']
    assert sha(raw)==r['sha'],'raw checksum'
    ids,proof,ph=prompt(key)
    if src in ('H84','H104'):proof='uid_only'
    out=[];vis={};history=hashlib.sha256();state=hashlib.sha256(js.dumps([r['platform'],uid]))
    ctx=hashlib.sha256(js.dumps(ids))
    records=[];steps=0;b0=None;edits=0;good=0;valid=True
    native=src=='H115'
    if native:
        tag=key[4:];j=J[tag]
        ev={e['n']:e for e in lines(checked('traces/'+tag+'.jsonl.gz'))}
        assert [x['state'] for x in ev.values()]==j['checks']
    if src in ('H64','H84'):assert checked('training/raw/'+key+'.jsonl.gz')==raw
    def seal():
        nonlocal valid
        final=sorted(vis.items())
        if len(final)!=32+min(b0,0):valid=False
        state.update(js.dumps([b0,final]));out.extend(x for _,x in final)
        ctx.update(js.dumps([b0,final]))
    for n,a in enumerate(lines(raw),1):
        b,s,q,c,h,t,p,w,bt,bp=unpack(a)
        if b!=b0:
            if b0 is None:
                assert -31<=b<=0,'first offset'
                if not ids or -(len(ids)%32)!=b:proof='offset_mismatch'
            else:
                seal()
                if b!=b0+32:valid=False
            b0=b;vis={};steps=0
        steps+=1
        if not (h==[i for i in range(max(-b,0),32) if i not in vis] and len(t)==len(p)==len(h) and
                len(set(c))==len(c)==len(w)>0 and all(i in h for i in c) and all(i in h for i in q)
                and MASK not in w and s==steps):valid=False
        history.update(js.dumps([b,s,q,c,h,t,p,w]))
        gate=b>=32 and len(q)==1 and len(h)>1 and max(p)<=.6 and max(p)-sorted(p)[-2]<=.02
        if gate:
            visible=sorted(vis.items())
            st=sha(js.dumps([state.hexdigest(),b,visible,h]))
            context=sha(js.dumps([ctx.hexdigest(),b,visible,h]))
            i=h.index(q[0]);assert p[i]==max(p),'q winner'
            origin='logged'
            if native:
                e=ev.pop(n)
                assert [s,b,h,t,p,q[0],st,[list(u) for u in visible]]==[e[k] for k in ('step','block','hidden','tokens','probs','qpos','state','visible')],'state mismatch'
                bt,bp=e['bf_tokens'],e['bf_probs'];origin=e['origin']
            has=bool(bt and bp and len(bt)==len(bp)==len(h))
            kind='unknown';bf='';bfpos=-1;btie=0;strict=0
            if has:
                f=min(range(len(h)),key=lambda l:(-bp[l],l!=i,h[l]))
                bfpos=h[f];btie=int(bp.count(max(bp))>1)
                kind=['clean','token_only','Pure','Mixed'][2*int(f!=i)+int(t[i]!=bt[i] or t[f]!=bt[f])]
                if native:assert (kind if kind!='clean' else 'same',bfpos)==(e['kind'],e['bfpos'])
                strict=int(t==bt);bf=sha(js.dumps([bt,bp]))
            records.append([key,n,b,s,len(h),q[0],bfpos,p[i],p[i]-sorted(p)[-2],kind,int(p.count(p[i])>1),btie,strict,edits,st,context,sha(js.dumps([h,t,p,q])),bf,origin if has else '',int(isinstance(a,dict) and (bool(a.get('capture')) or a.get('h64_index') is not None))])
        edits+=int(set(c)!=set(q) or w!=[t[h.index(i)] for i in c])
        vis.update(zip(c,w))
        good+=int(valid)
    seal()
    assert n==int(r['steps']),'steps'
    if r['path']:assert history.hexdigest()==r['path'],'path'
    if native:
        assert not ev and sha(js.dumps(out))==j['sequence'] and not edits and valid,'sequence'
    write.writerows(records)
    return [key,uid,r['mode'],r['platform'],src,r['complete'],r['sha'],history.hexdigest(),proof,ph,len(ids),sha(js.dumps(ids)),n,len(records),edits,good,len(out),int(valid),int(valid and proof not in ('offset_mismatch','unknown','mismatch')),sha(js.dumps(out))]
if __name__=='__main__':
    errors=[];seen=set();start=time.time()
    with gzip.open(D/'gates.csv.gz','wt',compresslevel=1,newline='') as fp,(D/'inventory.csv').open('w',newline='') as inv:
        cw=csv.writer(fp);iw=csv.writer(inv)
        cw.writerow('key n block step masks qpos bfpos p gap kind qtie btie strict prior state context qhash bfhash origin capture'.split())
        iw.writerow('key uid mode platform src complete sha path prompt_proof prompt_sha prompt_n ids_sha steps checks edits good_steps output_length valid ready out_sha'.split())
        for i,(k,raw) in enumerate(rawstream(),1):
            assert k not in seen;seen.add(k)
            try:iw.writerow(scan(k,raw,cw))
            except Exception:
                errors.append([k,traceback.format_exc()])
                if len(errors)<4:print(errors[-1])
            if i%100==0 or i==len(iv):print('Processed',i,'/',len(iv),'errors',len(errors),'s',round(time.time()-start));inv.flush()
    (D/'issues.json').write_bytes(js.dumps(dict(errors=errors,missing=sorted(set(iv)-seen))))
    assert not errors and seen==set(iv)
    print('Scan completed')
