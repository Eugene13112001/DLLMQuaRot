import csv,json,gzip,hashlib,zipfile,sys,html,io,random,math,shutil
import numpy as np
from pathlib import Path
from statistics import median
from collections import Counter
O=Path(__file__).resolve().parent
H=Path('dream_h29_rewind_24576_v1')
S=Path('dream_h17_recent32_margin01_24576_v1')
M=['qumix_k4v4','dllm_kvq_k4v4']
Z=H/'h29.zip'
sha=lambda b:hashlib.sha256(b).hexdigest()
expected=json.loads((H/'FINISHED').read_bytes())['sha256']
assert sha(Z.read_bytes())==expected
assert shutil.disk_usage(O).free>4*Z.stat().st_size
shutil.copyfile(Z,O/'source_h29.zip')
z=zipfile.ZipFile(O/'source_h29.zip')
j=lambda n:json.loads(z.read(n))
for name,h in j('manifest.json').items():assert sha(z.read(name))==h,name
print('Verified original archive',expected)
def save(name,rows):
    with (O/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader();w.writerows(rows)
tok=None
try:
    from tokenizers import Tokenizer
    cfg=j('protocol.json')
    path=Path(cfg['model'])/'tokenizer.json'
    if not path.exists():
        from huggingface_hub import hf_hub_download
        path=hf_hub_download(cfg['model'],'tokenizer.json',revision=cfg['revision'],local_files_only=True)
    tok=Tokenizer.from_file(str(path))
    print('Tokenizer',sha(Path(path).read_bytes()))
except Exception as ex:print('Token IDs + saved text fallback:',ex)
def dec(t):
    return tok.decode(t,skip_special_tokens=False) if tok else str(t)
def runs(t):
    x=np.asarray(t);out=[];events=[];last=-1
    for p in range(1,min(256,len(t)//3)+1):
        a=np.flatnonzero(np.diff(x[p:]==x[:-p],prepend=False,append=False))
        lo,hi=a[::2],a[1::2]+p
        for k in np.flatnonzero(hi-lo>=max(64,3*p)):
            events.append((int(lo[k]),int(hi[k]),p))
    for l,h,p in sorted(events,key=lambda e:(e[0],-e[1],e[2])):
        if h>last:out.append((l,h,p));last=h
    return out
def canon(t):
    t=tuple(t)
    return min(t[i:]+t[:i] for i in range(len(t)))
def firstdiff(a,b):
    return next((k for k,(x,y) in enumerate(zip(a,b)) if x!=y),min(len(a),len(b)) if len(a)!=len(b) else None)
def around(t,k):
    return dec(t[max(0,k-90):k+140]) if k is not None else ''
def code(t):return '' if t is None else dec([t])
def scan(name,meta):
    d=j(name);t=d['token_ids'];raw=z.read(name[:-5]+'.jsonl.gz')
    assert d['length']==len(t) and sha(raw)==d['trace_sha']
    hist=[];comm={};blocks={};ed=[]
    with gzip.open(io.BytesIO(raw),'rt') as f:
        for n,line in enumerate(f,1):
            x=json.loads(line);b=x['block'];h=x['hidden'];c=x['chosen']
            assert len(h)==len(x['tokens'])==len(x['probs']) and len(c)==len(x['q'])>0
            if c!=x.get('h17',c):ed.append(n)
            for k in c:
                a=b+k;v=x['tokens'][h.index(k)]
                assert a>=0 and a not in comm and (a>=len(t) or v==t[a]),(name,n,a)
                comm[a]=(n,v)
            blocks.setdefault(b,[]).append(x)
            hist.append(x)
    assert all(k in comm for k in range(len(t))) and len(hist)==d['passes']
    if 'edits' in d:
        assert len(ed)==d['edits'] and (ed or [0])[0]==d['expected_first']
        assert d['spent']==len(t)+d['discarded']<=24576
        assert d['correct']==(d['pred'] in d['gold'])
    for b,a in blocks.items():
        if b<0 or b+32>len(t):continue
        n=len(a)
        blockrows.append(dict(**meta,b=b,width=32/n,forced=sum(max(x['probs'])<.9 for x in a)/n,
           avg_top=sum(max(x['probs']) for x in a)/n,checks=sum('local' in x for x in a),
           changes=sum(x['chosen']!=x['q'] for x in a)))
    ev=runs(t)
    for l,h,p in ev:
        loops.append(dict(**meta,start=l,end=h,period=p,length=h-l,terminal=int(h==len(t)),fragment=dec(t[l:l+p])))
    term=ev[-1] if ev and ev[-1][1]==len(t) else None
    if 'terminal' in d:assert bool(term)==bool(d['terminal'])
    return d,hist,comm,term,ev
def fate(t,idx):return t[idx] if 0<=idx<len(t) else None
def compare(base,cur,meta):
    orig,old,comm,term,_=base
    d,hist,new,tail,ev=cur
    t=orig['token_ids'];u=d['token_ids'];n=d['expected_first']
    assert t[:d['rollback']]==u[:d['rollback']]
    diff=firstdiff(t[:len(u)],u)
    r=dict(**meta,correct=int(d['correct']),pred=d['pred'],gold=d['gold'],spent=d['spent'],
        length=len(u),cap=int(d['spent']==24576),reused=int(d['reused']),edits=d['edits'],terminal=int(bool(tail)),
        outcome='correct' if d['correct'] else 'loop' if tail else 'no_answer' if d['pred'] is None else 'wrong',
        onset=d['onset'],period=d['period'],rollback=d['rollback'],trigger=d['trigger'],
        pass_no=n,first_diff=diff,identical_prefix=int(diff is None),
        old_context=around(t,diff),new_context=around(u,diff),ending=dec(u[-150:]))
    if tail:
        l,h,p=tail;a,_,k=term
        r.update(new_onset=l,new_period=p,same_cycle=int(canon(t[a:a+k])==canon(u[l:l+p])))
    if not n:
        assert diff is None
        return r
    x=hist[n-1];b=x['block'];h=x['hidden'];s=x['probs']
    for a,y in zip(old[:n-1],hist[:n-1]):
        assert all(a[k]==y[k] for k in ['block','step','chosen','hidden'])
    ref=old[n-1]
    assert x['h17']==ref['chosen'] and h==ref['hidden'] and b==ref['block']
    a=x['h17'][0];v=x['chosen'][0];i=h.index(a);k=h.index(v)
    origpos=b+a;pos=b+v;token=x['tokens'][k]
    alt=sorted((z for z in h if z!=a),key=lambda j:(-s[h.index(j)],j))
    if meta['arm'] in ('C','Random'):
        assert d['edits']==1 and v==(alt[0] if meta['arm']=='C' else random.Random(d['seed']).choice(alt))
    r.update(block=b,step=x['step'],hidden=len(h),top=max(s),gap=max(s)-sorted(s)[-2],
        old_pos=origpos,new_pos=pos,distance=abs(v-a),shift=v-a,relative_to_onset=b-d['onset'],
        rank=1+sum(p>s[k] for p in s),alt_rank=1+alt.index(v),new_p=s[k],old_p=s[i],
        deferred=code(x['tokens'][i]),promoted=code(token),base_final_promoted=code(fate(t,pos)),
        new_final_deferred=code(fate(u,origpos)),deferred_wait=new[origpos][0]-n if origpos in new else None,
        base_wait=comm[pos][0]-n if pos in comm else None,
        promoted_changed=int(fate(t,pos)!=token) if pos<len(t) else None,
        deferred_changed=int(fate(u,origpos)!=x['tokens'][i]) if origpos<len(u) else None,
        candidate_match=int(ref['tokens']==x['tokens']),max_prob_delta=max(abs(o-p) for o,p in zip(ref['probs'],s)),
        diff_from_block=None if diff is None else diff-b,
        before=around(t,b),after=around(u,b))
    for position in h:
        loc=b+position;ix=h.index(position)
        neighbors.append(dict(**meta,position=loc,relative=position-v,p=s[ix],token=x['tokens'][ix],
          promoted=int(position==v),deferred=int(position==a),old=fate(t,loc),new=fate(u,loc),
          old_commit=comm.get(loc,(None,))[0],new_commit=new.get(loc,(None,))[0]))
    for length in (32,128,512):
        end=min(len(u),len(t),b+length)
        r['changed_'+str(length)]=sum(t[q]!=u[q] for q in range(b,end))
    return r
blockrows=[];loops=[];neighbors=[];results=[];paired=[];others=[];pages=[]
cases=j('cases.json')
assert len(cases)==15
for file in sorted(cases):
    stem=file[:-5];idx,m=stem.split('_',1)
    meta=dict(id=int(idx),mode=m)
    print('Checking',stem,flush=True)
    base=scan('source/'+file,dict(**meta,arm='H17'))
    assert base[3] and not base[0]['correct']
    other=M[1-M.index(m)]
    f=S/(idx+'_'+other+'.json')
    if f.exists():
        a=json.loads(f.read_bytes())
        assert a['budget']==24576 and a['gold']==base[0]['gold']
        ev=runs(a['token_ids'])
        others.append(dict(**meta,other=other,correct=int(a['correct']),pred=a['pred'],length=a['length'],
            terminal=int(bool(ev and ev[-1][1]==a['length'])),sha=sha(f.read_bytes())))
        (O/('other_'+f.name)).write_bytes(f.read_bytes())
    allr={};texts={'H17':base[0]['text']}
    for arm in ['A','B','C','Random']:
        cur=scan(stem+'_'+arm+'.json',dict(**meta,arm=arm))
        r=compare(base,cur,dict(**meta,arm=arm))
        results.append(r);allr[arm]=r
        d=cur[0];texts[arm]=d['text']
        if arm=='C':
            ct=d['token_ids'];cx=cur[1][r['pass_no']-1];cp=d['prompt']
        if arm=='Random':
            c=allr['C'];assert c['pass_no']==r['pass_no']>0
            rx=cur[1][r['pass_no']-1]
            same=all(cx[k]==rx[k] for k in ['block','step','hidden','tokens','q','h17','probs'])
            paired.append(dict(**meta,same_state=int(same),same_choice=int(r['new_pos']==c['new_pos']),
              same_output=int(ct==d['token_ids']),first_diff=firstdiff(ct,d['token_ids']),
              C=c['outcome'],Random=r['outcome'],C_pos=c['new_pos'],Random_pos=r['new_pos'],
              rank=r['rank'],distance=r['distance'],promoted=r['promoted'],old=r['base_final_promoted']))
            print(' Random',r['outcome'],'C',c['outcome'],'rank',r['rank'],'distance',r['distance'],
                'token',repr(r['promoted']),'old',repr(r['base_final_promoted']),'first_diff',r['first_diff'])
    esc=lambda x:html.escape(str(x))
    page='<h2>'+esc(stem)+'</h2><details><summary>Prompt and gold</summary><pre>'+esc(cp)+'\n'+esc(d['gold'])+'</pre></details>'
    for a in ('Random','C','A','B'):
        v=allr[a]
        page+='<h3>'+esc(a+' | '+v['outcome'])+'</h3>'
        if not v['reused']:
            page+='<pre>'+esc({k:v.get(k) for k in ['pass_no','block','onset','old_pos','new_pos','deferred','promoted','new_p','rank','first_diff','same_cycle']})+'</pre>'
            page+='<div><pre>H17\n'+esc(v['old_context'])+'</pre><pre>'+esc(a)+'\n'+esc(v['new_context'])+'</pre></div>'
    for a,txt in texts.items():page+='<details><summary>'+a+' full text</summary><pre>'+esc(txt)+'</pre></details>'
    pages.append(page)
(O/'index.html').write_text('<!doctype html><meta charset=utf-8><title>H29</title><style>body{font:16px system-ui;max-width:1300px;margin:auto;padding:2em;color:#142c45}div{display:grid;grid-template-columns:1fr 1fr;gap:12px}pre{white-space:pre-wrap;overflow-wrap:anywhere;min-width:0;background:#f1f5f8;padding:1em}summary{cursor:pointer;color:teal}h2{border-top:2px solid teal;padding-top:1em}</style><h1>H29 | H17 vs interventions</h1>'+''.join(pages),encoding='utf8')
for name,rows in [('arms',results),('paired_C_Random',paired),('other_H17',others),('cycles',loops),('blocks',blockrows),('neighbors',neighbors)]:
    if rows:save(name,rows)
assert len(results)==60 and len(paired)==15
print('C vs Random identical observed pass',sum(x['same_state'] for x in paired),'/15')
print('Same position',sum(x['same_choice'] for x in paired),'same output',sum(x['same_output'] for x in paired))
for m in M:
    print('\n',m)
    for arm in ('A','B','C','Random'):
        a=[r for r in results if r['mode']==m and r['arm']==arm]
        print(arm,dict(Counter(r['outcome'] for r in a)),'reused',sum(x['reused'] for x in a))
    a=[x for x in results if x['mode']==m and x['arm']=='Random']
    for group in ('correct','loop','other'):
        g=[x for x in a if (x['outcome'] if x['outcome'] in ('correct','loop') else 'other')==group]
        if g:
            print(group,'IDs',[x['id'] for x in g],'medians', {k:round(median(r[k] for r in g),4) for k in ('rank','distance','new_p','hidden','changed_32')},
              'identical prefix',sum(x['identical_prefix'] for x in g),'same cycle',sum(x.get('same_cycle',0) for x in g))
    a=[x for x in others if x['mode']==m]
    print('Other H17 on these IDs',len(a),'correct',sum(x['correct'] for x in a),'terminal',sum(x['terminal'] for x in a))
print('Shared IDs',sorted(set(x['id'] for x in paired if x['mode']==M[0])&set(x['id'] for x in paired if x['mode']==M[1])))
print('Exploratory only. First diff is in output order. Equal prefix may be truncated. No causal comparison across disjoint tasks.')
print('Verified',len(cases),'H17 and',len(results),'branches. Blocks',len(blockrows))
