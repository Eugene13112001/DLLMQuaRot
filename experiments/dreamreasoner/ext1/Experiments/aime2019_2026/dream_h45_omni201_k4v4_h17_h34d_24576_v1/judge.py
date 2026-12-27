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

prompt,raw,gold=json.load(sys.stdin)
if '<think>' in (prompt+raw) and '</think>' not in raw:out=['',0,'unfinished_thinking']
else:out=grade(raw,str(gold))
print(json.dumps(out))
