from pathlib import Path
import orjson as js,pandas as pd,hashlib,gzip,zipfile,shutil,sys,importlib.metadata,re,html
from markdown_it import MarkdownIt
D=Path.cwd()/'out'/'h167_offline'
src=Path(__file__).resolve().parent
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
for file in ['inputs.json','test_inputs.json']:
    for rel,h in js.loads((D/file).read_bytes()).items():
        assert sha((Path.home()/'Downloads' if rel.endswith('.zip') else D.parent)/rel)==h
read=lambda n:pd.read_csv(D/n,low_memory=False)
a=read('arithmetic.csv.gz')
g=read('forks.csv.gz')
t=read('tests.csv')
p=read('digit_steps.csv.gz')
assert len(g)==g.job.nunique()==1068 and (g.delta==-1).sum()==78
assert g.groupby('bench').size().to_dict()==dict(aime=906,omni=105,math=52,lcb=5)
assert read('changed.csv.gz').pair.nunique()==77 and len(read('heads.csv.gz'))==3456
assert read('anchor_coverage.csv').num.nunique()==91 and not read('anchor_coverage.csv').any_pass.any()
assert len(a[a['first']&a.bench.ne('train')])==5054
assert len(p)==16497 and p.err.sum()==92
assert ((p.ndiff==1)&(p.err==1)&(p.gap>0)).sum()==1
assert (p.before+p.simultaneous+p.slower==1).all()
assert t.query('family=="attention_main"').holm.min()>.05
case=g[g.id==3307].iloc[0]
assert case.no_follow and case.delta==-1 and case.bl==13 and case.A==18 and case.B==19
with gzip.open(D.parent/'h161_offline/texts.jsonl.gz') as stream:txt=dict(map(js.loads,stream))
timeline=[]
for r in a[(a['eq']=='5588-1692')&a['first']].itertuples():
    prefix=txt[r.digest].split('5588 - 1692 =')[0]
    assert len(prefix)<len(txt[r.digest]) and prefix.count('3996')==2 and prefix.count('3896')==0
    assert '5588' in prefix and '1692' in prefix
    timeline.append(dict(trace=r.sha,mode=r.mode,arm='A' if r.digest==case.Adig else 'B' if r.digest==case.Bdig else 'other',
             old_3996=2,old_3896=0,operand_steps=r.operands,rhs_steps=r.rhs,result=r.val,start=r.start))
pd.DataFrame(timeline).to_csv(D/'aime2045.csv',index=False)
assert len(timeline)==7 and sum(r['result']==3996 for r in timeline)==1
for r in a.itertuples():
    assert r.truth=={'+':r.lhs_x+r.lhs_y,'-':r.lhs_x-r.lhs_y,'*':r.lhs_x*r.lhs_y}[r.op]
    assert len(r.rhs.split())==len(str(r.val))
    assert r.err==int(r.val!=r.truth)
    assert r.ndiff==sum(i!=j for i,j in zip(str(r.val),str(r.truth)))
# Render disclosure times relative to the final operand, one tile per digit.
def strip(r):
    left=list(map(int,r.operands.split()))
    rhs=list(map(int,r.rhs.split()))
    last=max(left)
    def tile(t,ch,bad=False):
        return f'<span class="digit {"bad" if bad else ""}">{ch}<small>{t-last:+}</small></span>'
    digits=[tile(t,ch) for t,ch in zip(left,str(r.lhs_x)+str(r.lhs_y))]
    digits.insert(len(str(r.lhs_x)),r.op)
    return ' '.join(digits)+' = '+' '.join(tile(t,ch,ch!=ok) for t,ch,ok in zip(rhs,str(r.val),str(r.truth)))
cards=[]
for r in a[a['first']&a.bench.ne('train')&((a.err==1)|(a['eq']=='5588-1692'))].sort_values(['uid','mode','start']).itertuples():
    title=f'{html.escape(r.uid)} · {"QuMix" if r.mode=="Q" else "dLLM-KVQ"} · {r.sha[:10]} · токен {r.start}'
    cards.append(f'<section><b>{title}</b><div>{strip(r)}</div>Верно {r.truth} · значение {r.val} встречалось в предыдущих блоках {r.got_n} раз(а)<details><summary>Фрагмент и шаги</summary><pre>{html.escape(r.ctx)}\n{r.order}</pre></details></section>')
assert len(cards)==72
body=MarkdownIt('commonmark',{'html':False}).enable('table').render((src/'README.md').read_text('utf8'))

page="""<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>H167 · Порядок раскрытия</title>
<style>body{font:17px/1.6 system-ui;color:#162938;background:#f8fafb;margin:auto;max-width:970px;padding:4vw}h1,h2{letter-spacing:-.03em;line-height:1.2}h2{margin-top:2em;color:#085550}table{width:100%;border-collapse:collapse;font-size:.94em;display:block;overflow:auto}td,th{padding:.48em .75em;text-align:right;border-bottom:1px solid #c8d7dc}td:first-child,th:first-child{text-align:left}th{background:#e5efee}a,summary{color:#006566;cursor:pointer}section{background:white;border:1px solid #d5e0e5;border-radius:12px;padding:1em;margin:1.2em 0;break-inside:avoid}section div{margin:1em 0;white-space:nowrap;overflow-x:auto}.digit{display:inline-block;text-align:center;padding:6px;min-width:1.25em;background:#d9eeeb;color:#174943;border-radius:6px;font-weight:bold}.bad{background:#ffdfca;color:#8f2f03}small{display:block;font:14px monospace}pre{white-space:pre-wrap;overflow-wrap:anywhere}nav{display:flex;justify-content:space-between;border-bottom:1px solid #94b5b4;padding-bottom:1em}section b{overflow-wrap:anywhere}</style>
<nav id="top">DreamReasoner · H167 <a href="#cases">Перейти к 72 примерам ↓</a></nav>"""+body+"""
<h2 id="cases">Шаги раскрытия по цифрам</h2><p>66 ошибочных записей и 6 верных сравнений AIME 2045. Под каждой цифрой указана разница в шагах относительно раскрытия последней цифры операндов. Ноль означает тот же шаг, минус означает более раннее раскрытие. Оранжевым выделены неверные цифры. Номера токенов начинаются с нуля.</p>"""+''.join(cards)+'<a href="#top">В начало ↑</a></html>'
(D/'H167.html').write_text(page,encoding='utf8')
for name in ['README.md','analysis.py','bundle.py','collect.py','common.py']:
    shutil.copyfile(src/name,D/name)
(D/'versions.json').write_bytes(js.dumps({'python':sys.version,**{n:importlib.metadata.version(n) for n in ('pandas','numpy','orjson','markdown-it-py','tokenizers')}}))
manifest=D/'SHA256.txt'
files=sorted(p for p in D.iterdir() if p.is_file() and p!=manifest)
manifest.write_text(''.join(f'{sha(p)}  {p.name}\n' for p in files),encoding='utf8')
archive=D.parent/'H167_Offline.zip'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=5) as z:
    for p in files+[manifest]:z.write(p,p.name)
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None
    for line in z.read('SHA256.txt').decode().splitlines():
        assert hashlib.sha256(z.read(line[66:])).hexdigest()==line[:64]
print('Validated',len(g),'forks',len(cards),'examples',len(read('digit_steps.csv.gz')),'result digits',len(files)+1,'files')
print(archive,archive.stat().st_size,sha(archive))
