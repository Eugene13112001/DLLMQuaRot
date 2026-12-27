import sys
from pathlib import Path
src,d=map(Path,sys.argv[1:3])
s=src.read_text()
def sub(x,y):
    global s
    if s.count(x)!=1: raise RuntimeError('Unexpected test17.py: '+x)
    s=s.replace(x,y)
sub('def probe32(','''change('max_new_tokens=16384','max_new_tokens=24576')
change('intervened=branch["changed"]>0','intervened=bool(branch["changed"] or branch["token_changes"])')
change('if not intervened: assert tokens==expected','if not intervened: assert (tokens==expected if len(expected)<16384 else tokens[:16384]==expected)')
def probe32(''')
sub('if margin>=.01:',"if run['name']=='B' and margin>=.01:")
sub("    row['chosen']=ch",'''    # Keep original candidate list t intact, modify the actual sampling tensor.
    if 'local' in row:
        pos=ch[0]
        idx=h.index(pos)
        new=row['local_tokens'][idx]
        if new!=t[idx]:
            run['token_changes']+=1
            ids[0,pos]=new
    row.update(chosen=ch,committed=ids[0,ch].tolist(),position_changed=(ch!=q),
        token_changed=any(int(ids[0,k])!=t[h.index(k)] for k in ch),
        arm=run['name'],prompt_length=n)''')
sub("run['tokens_by_pos'][pos]=t[h.index(k)]","run['tokens_by_pos'][pos]=int(ids[0,k])")
sub("for i in ids:\n    kf=", """# Archived 24576 correctness, derived from verified extension report 2026-12-08.
# No loss of a previously correct answer, unchanged prefixes. No use in decoding.
fix24={'qumix_k4v4':{2038,2048,2061},'dllm_kvq_k4v4':{2024}}
for i in ids:
    kf=""")
start=s.index("        dest=O/f'{i}_{m}.json'")
end=s.index('def verified(job):',start)
s=s[:start]+'''        if i in fix24[m]:
            assert not ctrl['correct'] and len(ctrl['token_ids'])==16384
        for arm in ('A','B'):
            dest=O/f'{i}_{m}_{arm}.json'
            tr=dest.with_suffix('.jsonl.gz')
            base=dict(id=i,mode=m,arm=arm,cap=24576,
                control=int(bool(ctrl['correct']) or i in fix24[m]),
                control16=int(ctrl['correct']),control16_pred=ctrl['pred'],
                control16_length=len(ctrl['token_ids']),control_file=str(f),
                file=str(dest),trace=str(tr))
            jobs.append((c,item,prompt,key+arm,dest,tr,base))
assert len(jobs)==332
'''+s[end:]
start=s.index('def report():')
end=s.index('for job in jobs:',start)
s=s[:start]+'''def report():
    if rows:
        with (O/'per_id.tmp').open('w',newline='') as h:
            w=csv.DictWriter(h,fieldnames=rows[0])
            w.writeheader();w.writerows(rows)
        (O/'per_id.tmp').replace(O/'per_id.csv')
    lines=[f'Checked {len(rows)}/332 | 83 IDs x 2 methods x A/B | max_new_tokens=24576']
    for m in modes:
        pairs={}
        for arm in ('A','B'):
            g=[x for x in rows if x['mode']==m and x['arm']==arm]
            pairs[arm]={x['id']:int(x['correct']) for x in g}
            def total(k):return sum(x[k] for x in g)
            fixed=[x['id'] for x in g if x['correct']>x['control']]
            lost=[x['id'] for x in g if x['correct']<x['control']]
            lines.append(f"{m} H19-{arm} {len(g)}/83 control24={total('control')} correct={total('correct')} fixed={fixed} spoiled={lost} checks={total('checks')} swaps={total('changed')} token_changes={total('token_changes')} native_nfe={total('nfe')} cycles={sum(x['cycle']>0 for x in g)}")
        a,b=pairs['A'],pairs['B']
        common=sorted(a.keys()&b.keys())
        lines.append(f"{m} paired={len(common)} B_wins={[i for i in common if b[i]>a[i]]} A_wins={[i for i in common if a[i]>b[i]]}")
    text=chr(10).join(lines)+chr(10)
    (O/'summary.tmp').write_text(text)
    (O/'summary.tmp').replace(O/'summary.txt')
    print(text,flush=True)
'''+s[end:]
sub("    assert all(d[k]==v for k,v in base.items())","""    assert d['length']<=24576 and d['token_changes']<=d['checks']
    assert d['arm']=='B' or d['changed']==0
    assert all(d[k]==v for k,v in base.items())""")
sub("print('H17 CPU OK | b32 greedy .9 cap16384 | top<=.60 gap<=.02 margin>=.01 | no swap cap')","print('H19 CPU OK | 332 jobs | b32 greedy .9 cap24576 | top<=.60 gap<=.02 B margin>=.01')")
sub('if len(rows)<166:', 'if len(rows)<332:')
sub("run=dict(name='h17',","run=dict(name=base['arm'],token_changes=0,")
sub("**{k:run[k] for k in ('changed','proposed','checks','passes')}","prompt=prompt,model_revision=p.REV,signature=sig,**{k:run[k] for k in ('changed','proposed','checks','passes','token_changes')}")
sub('assert len(rows)==len(jobs)==166','assert len(rows)==len(jobs)==332')
s=s.replace('166/166','332/332').replace('h17.zip','h19.zip')
sub("    part.replace(tr)\n    tokens=run['tokens']", """    tokens=run['tokens']
    assert len(tokens)<=24576
    assert base['arm']=='B' or run['changed']==0
    with gzip.open(part,'rt') as fp:
        assert sum(1 for _ in fp)==run['passes']
    part.replace(tr)""")
sub("    write(O/'runtime.json',","    write(O/f'runtime_{time.time_ns()}.json',")
compile(s,'test19.py','exec')
for name,data in [('test19.py',s),('source17.py',src.read_text())]:
    path=d/name
    if path.exists():
        assert path.read_text()==data, 'Existing H19 version differs; preserved'
    else:
        path.write_text(data)
print('Prepared',d/'test19.py')
