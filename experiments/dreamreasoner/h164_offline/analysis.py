"""Run from the repo root: python experiments/dreamreasoner/h164_offline/analysis.py"""
import bisect, csv, gzip, hashlib, json, re, shutil, zipfile
from collections import defaultdict, Counter
from pathlib import Path
from fractions import Fraction
from replay import tail_tests

if not __debug__:
    raise RuntimeError('Assertions required')
src=Path(__file__).resolve().parent
root=Path.cwd()/'out'
a=root/'h161_offline'
b=root/'h163_review'
out=root/'h164_offline'
out.mkdir(exist_ok=True)
files=[]
inputs={}
def sha(data):
    return hashlib.sha256(data).hexdigest()
def get(path):
    inputs[path.parent.name+'/'+path.name]=sha(path.read_bytes())
    return (gzip.open if path.suffix=='.gz' else open)(path,'rt',encoding='utf-8-sig')
def csvin(path):
    with get(path) as f:return list(csv.DictReader(f))
def read(name):
    with get(a/(name+'.jsonl.gz')) as f:return dict(map(json.loads,f))
def write(name,data):
    f=out/name
    files.append(f)
    if isinstance(data,str):
        f.write_bytes(data.encode('utf8'))
    else:
        with f.open('w',encoding='utf-8-sig',newline='') as h:
            writer=csv.DictWriter(h,fieldnames=data[0])
            writer.writeheader()
            writer.writerows(data)
def lines(name):
    with get(src/name) as f:
        for x in f:
            if x.strip():yield x.strip().split('|')
def indexed(name):
    return {int(r['num']):r for r in csvin(a/name)}
ix=indexed('index.csv')
anchors=indexed('anchors.csv')
texts=read('texts')
ids=read('selected')
ends=read('token_ends')
steps=read('schedule')
t={i:texts[ix[i]['digest']] for i in ix}
def primary(file):
    return {r['key']:r for r in csvin(a/file) if r['family']=='order' and r['primary']=='True'}
all_src=primary('all.csv.gz')
cx=primary('contrasts.csv.gz')
timeline=[r for r in csvin(b/'timeline_all.csv') if r['primary']=='True']
assert len(timeline)==len(all_src)==1068 and {r['id'] for r in timeline}==set(all_src)
groups=defaultdict(list)
ev=[]
for r in timeline:
    k=r['id']
    y=all_src[k]
    assert (y['uid'],y['mode'],y['kind'],y['A_sha'],y['B_sha'],float(y['delta']))==(
        r['uid'],r['mode'],r['kind'],r['A_trace'],r['B_trace'],float(r['delta']))
    if r['delta']=='0':continue
    q=cx[k]
    i,j=int(q['wrong']),int(q['correct'])
    assert q['kind']==r['kind'] and q['uid']==r['uid']==ix[i]['uid']==ix[j]['uid']
    assert ix[i]['mode']==ix[j]['mode']==r['mode']
    f=int(q['first_diff'])
    assert ids[i][:f]==ids[j][:f] and ids[i][f:f+1]!=ids[j][f:f+1]
    row={h:r[h] for h in ('id','uid','mode','kind','delta','no_follow','strict','A_trace','B_trace','n','offset')}
    row.update(pair=f'{i}-{j}',wrong=i,correct=j,first_diff=f)
    for n,role in [(i,'rejected'),(j,'accepted')]:
        arm='A' if (n==i)==(r['delta']=='1') else 'B'
        h=y[arm+'_sha']
        assert y[arm+'dig']==ix[n]['digest']==sha(json.dumps(ids[n],separators=(',',':')).encode())
        assert len(steps[h])==len(ends[n])==len(ids[n]) and ends[n][-1]==len(t[n].encode())
        assert int(float(y['grade'+arm]))==int(n==j)
        row[role]=h
    groups[i,j].append(row)
    ev.append(row)
assert len(ev)==len(cx)==len(set(x['id'] for x in ev))==157 and len(groups)==77
assert len(set((t[i],t[j]) for i,j in groups))==77
assert len(set(x['uid'] for x in ev))==50
if (b/'mechanism_77.csv').exists():
    old=csvin(b/'mechanism_77.csv')
    assert {(int(r['wrong_H161']),int(r['correct_H161'])):int(r['n_events']) for r in old}=={k:len(u) for k,u in groups.items()}
notes={}
special={}
for ns,*v in lines('decisions.txt'):
    for n in map(int,ns.split()):
        assert n not in notes
        notes[n]=v
for ns,j,*v in lines('rechecks.txt'):
    for n in map(int,ns.split()):
        assert (n,int(j)) not in special
        special[n,int(j)]=v
assert special.keys()<=groups.keys() and notes.keys()=={i for i,j in groups}
tests=tail_tests()
assert tests.keys()<=notes.keys()
def boxed(n):
    v=t[n].rsplit('boxed',1)[1]
    v=re.sub(r'\\dfrac\{(\d+)\}\{(\d+)\}',r'\1/\2',v)
    return Fraction(re.match(r'\{(?:n=)?(-?\d+(?:/\d+)?)',v)[1])
def find(n,pattern,start=0,last=False):
    idx=[x.start() for x in re.finditer(r'\S',t[n]) if x.start()>=start]
    s=''.join(t[n][k] for k in idx).lower()
    target=''.join(pattern.split()).lower()
    p=(s.rfind if last else s.find)(target)
    assert p>=0 and target,(n,pattern)
    return idx[p],idx[p+len(target)-1]+1
def tok(n,p):
    return bisect.bisect_right(ends[n],len(t[n][:p].encode()))
def context(n,x,y):
    return ' '.join(t[n][max(x-100,0):y+116].split())
rows=[]
markers=[]
timing=[]
for (i,j),g in sorted(groups.items()):
    aa=anchors[i]
    fate,mark,why,route,how=notes[i]
    if aa['status']=='specific':assert fate in ('rule','scope','value')
    else:assert fate==aa['status']
    kinds=sorted({x['kind'] for x in g})
    assert len(set(x['first_diff'] for x in g))==1
    row=dict(pair=g[0]['pair'],task=aa['uid'],quantizer={'Q':'QuMix','K':'dLLM-KVQ'}[aa['mode']],
        kinds='+'.join(kinds),wrong=i,correct=j,n_events=len(g),event_ids=' '.join(x['id'] for x in g),
        first_diff=g[0]['first_diff'],err_start=aa['start'],err_end=aa['pos'],phase=aa['phase'],
        relative=cx[g[0]['id']]['relative'],status=aa['status'],category=aa['category'],
        fate=fate,assessment=aa['assessment'],why=why)
    def point(n,tag,x,y):
        lo,hi=tok(n,x),tok(n,y-1)
        role='rejected' if n==i else 'accepted'
        markers.append(dict(pair=row['pair'],text=n,role=role,tag=tag,start=x,end=y,token_start=lo,token_end=hi,
            excerpt=t[n][x:y],context=context(n,x,y)))
        for e in g:
            sch=steps[e[role]]
            offset=cx[e['id']]['block']
            timing.append(dict(pair=row['pair'],id=e['id'],text=n,role=role,tag=tag,trace=e[role],
                start_step=min(sch[lo:hi+1]),end_step=max(sch[lo:hi+1]),
                block_relative_to_choice=(hi-int(offset))//32,token_end=hi))
    x,y=int(aa['char']),int(aa['stop'])
    assert tok(i,x)==int(aa['start']) and tok(i,y-1)==int(aa['pos'])
    point(i,'anchor',x,y)
    if i!=122:
        p,q=find(i,mark,y,last=len(mark)<=4)
        point(i,'consequence',p,q)
    # Earlier or competing claims, independent of the inherited H161 anchor.
    extras={
        162:[('correct_option','9 times area of ABC = 54'),('dismissal','That seems too large')],
        163:[('correct_option','area = 9 * 6 = 54'),('coordinate_check','area CDE = 0.5*3*3 = 4.5')],
        195:[('index','200th solution corresponds to k = 199'),('local_check','check: kπ + δ')],
        197:[('index','200th solution corresponds to k = 199'),('conflict','For k=0, RHS = -π/2'),('original_equation','tan x positive, while x - π/2 is negative')],
        120:[('control','regular tetrahedron where all edges equal e')],
        213:[('objection','334+335=669 which is in set'),('reintroduced','all *not* sums')],
        121:[('retained','23/42. P(grand prize)')],
        81:[('other_check','Check if any alternative arrangement could increase M')],
        146:[('recovered_list','11,10,9,8,7,6,4'),('missing_item','4+6+7+8+10+11')],
        78:[('parity','9 odd => black')],
        36:[('self_check','m=3 => F_4=3 correct')],
    }
    for n in (i,j):
        pos=0
        for tag,h in extras.get(n,[]):
            pos,stop=find(n,h,pos)
            point(n,tag,pos,stop)
            pos=stop
    if (i,j) in special:
        route,h1,h2,h3,how=special[i,j]
        pos=0
        for tag,h in zip(['candidate','test','resolution'],[h1,h2,h3]):
            if h:
                pos,stop=find(j,h,pos)
                point(j,tag,pos,stop)
                pos=stop
    row.update(route=route,how=how)
    for n,key in ((i,'wrong_end'),(j,'accepted_end')):
        row[key]=' '.join(t[n][-265:].split())
    if i in tests:
        assert boxed(i)==Fraction(tests[i]['original']) and boxed(j)==Fraction(tests[i]['accepted'])
    row['test_matches']=tests[i]['matches'] if i in tests else ''
    rows.append(row)
assert sum(x['relative']=='prefix' and x['status']=='specific' for x in rows)==2
write('pairs.csv',rows)
write('events.csv',ev)
write('markers.csv',markers)
write('timing.csv',timing)
rep=[dict(text=n,uid=ix[n]['uid'],mode=ix[n]['mode'],kinds='+'.join(sorted({x['kind'] for x in ev if x['wrong']==n})),
          pairs=' '.join(r['pair'] for r in rows if r['wrong']==n),**r) for n,r in sorted(tests.items())]
write('substitutions.csv',rep)
common=[]
for uid in sorted({r['task'] for r in rows}):
    task=[r for r in rows if r['task']==uid]
    if len({r['quantizer'] for r in task})<2:continue
    record={'task':uid}
    for mode in ('QuMix','dLLM-KVQ'):
        for field in ('pair','kinds','fate','route'):
            record[mode+'_'+field]=' '.join(sorted({r[field] for r in task if r['quantizer']==mode}))
    common.append(record)
write('matched_tasks.csv',common)
agg=[]
for m in ('All','QuMix','dLLM-KVQ'):
    for kind in ('All','Pure','Mixed','Pure-only','Mixed-only','Both'):
        def include(v):
            if kind=='All':return True
            if kind=='Both':return '+' in v
            if kind.endswith('-only'):return v==kind[:-5]
            return kind in v
        u=[x for x in rows if m in ('All',x['quantizer']) and include(x['kinds'])]
        seen={x['pair'] for x in u}
        ee=[e for e in ev if e['pair'] in seen and (kind not in ('Pure','Mixed') or kind==e['kind'])]
        rev=[x for x in u if x['route']=='revision']
        tails={x['wrong'] for x in u if x['wrong'] in tests}
        line=dict(mode=m,kind=kind,pairs=len(u),tasks=len({x['task'] for x in u}),events=len(ee),
            fixes=sum(e['delta']=='1' for e in ee),losses=sum(e['delta']=='-1' for e in ee),
            accepted_texts=len({r['correct'] for r in u}),rejected_texts=len({r['wrong'] for r in u}),
            revision_texts=len({x['correct'] for x in rev}),revision_tasks=len({x['task'] for x in rev}),
            substitutions=len(tails),matches=sum(tests[n]['matches'] for n in tails))
        for col,keys in [('route','revision trial audit other fragile grading'),('fate','rule value scope output guess unresolved grading')]:
            counts=Counter(r[col] for r in u)
            assert set(counts)<=set(keys.split())
            for key in keys.split():line[col+'_'+key]=counts[key]
        agg.append(line)
        if kind in ('All','Pure','Mixed','Both'):
            print(m,kind,*list(line.values())[2:])
write('summary.csv',agg)
write('sources.json',json.dumps(inputs,indent=2))
for name in ['analysis.py','replay.py','decisions.txt','rechecks.txt','report.py','README.md','verify.py']:
    f=src/name
    if f.exists():
        if f.resolve()!=(out/name).resolve():shutil.copyfile(f,out/name)
        files.append(out/name)
if (src/'report.py').exists():
    from report import render
    write('H164.html',render(rows,agg,markers,t,tests))
write('SHA256.txt',''.join(sha(f.read_bytes())+'  '+f.name+'\n' for f in files))
archive=out/'H164_Offline.zip'
with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
    for f in files:z.write(f,f.name)
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None
    assert all(sha(z.read(l[66:]))==l[:64] for l in z.read('SHA256.txt').decode().splitlines())
print(archive,sha(archive.read_bytes()))
