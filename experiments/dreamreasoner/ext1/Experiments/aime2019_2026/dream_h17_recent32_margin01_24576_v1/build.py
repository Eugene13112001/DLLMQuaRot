import sys
from pathlib import Path
src,d=map(Path,sys.argv[1:3])
s=src.read_text()
def sub(a,b):
    global s
    assert s.count(a)==1,a
    s=s.replace(a,b)
sub('def probe32(',"""original_replay=src
change('max_new_tokens=16384','max_new_tokens=24576')
change('if not intervened: assert tokens==expected','if not intervened: assert (tokens==expected if len(expected)<16384 else tokens[:16384]==expected)')
def probe32(""")
line=next(x for x in s.splitlines() if x.startswith('sig='))
sub(line,"H=O.parent/'dream_h17_recent32_margin01_v1'\n"+line.replace('sig=', 'oldsig=').replace('Path(__file__)',"(H/'test17.py')").replace('src.encode()', 'original_replay.encode()')+'\n'+line)
sub('        jobs.append((c,item,prompt,key,dest,tr,base))',"""        old=H/dest.name
        ot=H/tr.name
        prev=p.read(old)
        oldkey=p.digest(oldsig.encode()+qf.read_bytes()+kf.read_bytes()+f.read_bytes())
        assert prev['key']==oldkey and prev['trace_sha']==p.digest(ot.read_bytes()),old
        assert all(prev[k]==v for k,v in dict(base,file=str(old),trace=str(ot)).items()),old
        n=len(prev['token_ids'])
        assert n==prev['length'] and 0<n<=16384 and tok.eos_token_id not in prev['token_ids'],old
        assert prev['correct']==(prev['pred'] in c['gold'])
        extra=i in ({2038,2048,2061} if m==modes[0] else {2024})
        if extra:assert not base['control'] and base['control_length']==16384
        for field in ('control','control_pred','control_length','control_nfe','control_cycle','control_file','bf16'):
            base[field+'16']=base.pop(field)
        base.update(control=int(base['control16'] or extra),bf16=int(base['bf1616'] or i in (2016,2032,2057)),
            original_length=n,original_correct=int(prev['correct']),original_pred=prev['pred'],
            original_file=str(old),original_sha=p.digest(old.read_bytes()),extended=int(n==16384),budget=24576)
        key=p.digest((key+base['original_sha']).encode())
        if n<16384 and not dest.exists():
            tmp=tr.with_suffix('.copy')
            shutil.copyfile(ot,tmp)
            tmp.replace(tr)
            prev.update(base,key=key)
            write(dest,prev)
        jobs.append((c,item,prompt,key,dest,tr,base))
plan={m:[j[0]['id'] for j in jobs if j[6]['extended'] and j[6]['mode']==m] for m in modes}
print('Capped H17 only:',plan,flush=True)
write(O/'plan.json',plan)""")
sub("base[field+'16']","base[field+'_16k']")
s=s.replace("base['control16']","base['control_16k']").replace("base['bf1616']","base['bf16_16k']")
sub("    assert d['changed']", """    prior=p.read(Path(base['original_file']))
    assert d['token_ids'][:16384]==prior['token_ids'] and d['length']<=24576,dest
    if not base['extended']:assert d['trace_sha']==prior['trace_sha']
    assert d['changed']""")
sub('fieldnames=rows[0]',"fieldnames=sorted(set().union(*(x.keys() for x in rows)))")
sub(next(x for x in s.splitlines() if 'lines.append(f"checks=' in x),"""        lines.append(f"extended={total('extended')}/{len(plan[m])} cap24={sum(x['length']==24576 for x in g)} fixed_by_extension={[x['id'] for x in g if x['correct']>x['original_correct']]} lost_by_extension={[x['id'] for x in g if x['correct']<x['original_correct']]}")""")
sub("cap16384","cap24576")
sub("    write(O/'runtime.json',","    write(O/f'runtime_{time.time_ns()}.json',")
sub("    print('Starting',dest.name,flush=True)","    assert base['extended']==1\n    print('Starting',dest.name,flush=True)")
sub("    part.replace(tr)\n    tokens=run['tokens']", """    tokens=run['tokens']
    prior=p.read(Path(base['original_file']))
    if tokens[:16384]!=prior['token_ids'] or len(tokens)>24576:
        bad=O/f'mismatch_{dest.stem}_{time.time_ns()}.json'
        write(bad,dict(token_ids=tokens,original=base['original_file']))
        part.replace(bad.with_suffix('.jsonl.gz'))
        raise RuntimeError(f'H17 prefix mismatch: {bad}')
    with gzip.open(part,'rt') as fp:assert sum(1 for _ in fp)==run['passes']
    part.replace(tr)""")
sub("    for f in O.iterdir():","""    for f in H.iterdir():
        if f.is_file() and f.suffix in ('.json','.py','.csv','.txt','.gz','.sh','.log'):
            z.write(f,'original16/'+f.name)
    for f in O.iterdir():""")
s=s.replace('h17.zip','h17_24576.zip')
compile(s,'extend17.py','exec')
f=d/'extend17.py'
if f.exists():assert f.read_text()==s,'Different existing version'
else:f.write_text(s)
