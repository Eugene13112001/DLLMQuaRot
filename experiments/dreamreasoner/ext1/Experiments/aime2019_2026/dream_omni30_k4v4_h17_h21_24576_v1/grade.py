import csv,json,sys,re,os,importlib.metadata
from pathlib import Path
from math_verify import parse,verify,LatexExtractionConfig
O=Path(__file__).resolve().parent
def parse_box(x):
    return parse(r'\boxed{'+x+'}',extraction_config=[LatexExtractionConfig()],fallback_mode='no_fallback',parsing_timeout=0 if os.name=='nt' else 3)
def eq(x,y):
    return bool(x and y and verify(x,y,timeout_seconds=0 if os.name=='nt' else 4))
assert importlib.metadata.version('math-verify')=='0.9.0'
assert eq(parse_box('2'),parse_box(r'\frac{4}{2}')) and not eq(parse_box('1'),parse_box('2'))
def grade(text,gold):
    part=text.rsplit('</think>',1)[-1]
    matches=list(re.finditer(r'\\boxed\s*\{',part))
    if not matches:return '',0,'no_box'
    start=matches[-1].end();depth=1
    for j in range(start,len(part)):
        depth+=(part[j]=='{')-(part[j]=='}')
        if not depth:break
    if depth:return '',0,'incomplete'
    v=part[start:j].strip()
    if not v or len(v)>512:return v,0,'manual'
    if re.fullmatch(r'[+-]?\d+',v):return v,int(int(v)==int(gold)),'integer'
    try:
        a=parse_box(v)
        if not a:return v,0,'unparsed'
        return v,int(eq(parse_box(gold),a)),'math_verify'
    except Exception:return v,0,'manual'
assert grade(r'\boxed{-9}','-9')[1] and grade(r'\boxed{288000}','288000')[1]
if sys.argv[1]=='test':print('Math-Verify OK');sys.exit()
def rows(name):
    with (O/name).open(encoding='utf-8-sig') as h:return list(csv.DictReader(h))
plan=json.loads((O/'plan.json').read_bytes())
items={}
for r in rows('progress.csv'):
    i,a=r['id'],r['arm']
    x=json.loads((O/f'{i}_{a}.json').read_bytes())
    raw=x['raw_text']
    if '<think>' in (plan[i]['prompt']+raw) and '</think>' not in raw:
        v,c,s='',0,'unfinished_thinking'
    else:v,c,s=grade(raw,plan[i]['gold'])
    items[i,a]=dict(**r,answer=v,correct=c,grade_status=s,gold=plan[i]['gold'],difficulty=plan[i]['difficulty'],selected=a)
if (O/'h21_routes.csv').exists():
    for r in rows('h21_routes.csv'):
        arm=r['mode']+'_h21_offline'
        items[r['id'],arm]=dict(items[r['id'],r['selected']],arm=arm)
tmp=O/'per_id.tmp'
with tmp.open('w',newline='',encoding='utf-8-sig') as f:
    w=csv.DictWriter(f,fieldnames=list(next(iter(items.values()))))
    w.writeheader();w.writerows(items.values())
tmp.replace(O/'per_id.csv')
s=['Omni-MATH pilot | cap 24576 | H21 offline | last boxed answer']
for a in sorted(set(k[1] for k in items)):
    g=[x for (i,k),x in items.items() if k==a]
    s.append(f"{a} {sum(x['correct'] for x in g)}/{len(g)} review={sum(x['grade_status'] not in ('integer','math_verify') for x in g)} mean_length={sum(int(x['length']) for x in g)/len(g):.1f}")
text='\n'.join(s)+'\n';print(text);(O/'summary.txt').write_text(text)
