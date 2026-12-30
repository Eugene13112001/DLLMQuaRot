from pathlib import Path
import pandas as pd,numpy as np,zipfile,os,io,hashlib,gzip,json,ast,re
from tokenizers import Tokenizer
os.chdir(Path(__file__).parent)
B=Path('../h150_offline')
tk=Tokenizer.from_file(str(B/'tokenizer.json'))
f=np.load(B/'tokens.npz');ids=f['ids'];o=f['offset']
T={k:ids[o[i]:o[i+1]].tolist() for i,k in enumerate(f['tags'])}
z=zipfile.ZipFile(Path.home()/'Downloads/h115_full.zip')
x=pd.read_csv('cohort.csv')
G=pd.read_csv(B/'gates.csv.gz',low_memory=False)
G=G[G.tag.isin(x.tag)].copy()
g={k:v for k,v in G.groupby('tag')}
bl=pd.read_csv(B/'blocks.csv.gz')
bs=bl.groupby('tag').block.min().to_dict()
tags=pd.read_csv('anchors.tsv',sep='\t').set_index('tag')
eq={'ext_00978_K':'same_coordinates','ext_00761_K':'same_number_units','ext_01118_Q':'same_number_spacing'}
out=[];events=[]
for r in x.itertuples():
 k=r.tag;t=T[k];text=tk.decode(t,skip_special_tokens=False)
 assert len(t)==r.length
 anchor=None;left=right=None
 kind='retained' if not r.loss else eq.get(k,'unresolved' if r.think_end else 'unfinished')
 if len(t)>=64:
    for period in range(1,257):
        a=len(t)-1
        while a>=period and t[a]==t[a-period]:a-=1
        if len(t)-a-1+period>=max(64,3*period):
            anchor=a+1-period;kind="loop";break
    if bool(r.term)!=(anchor is not None):print('mismatch',k,r.term,anchor)
    if anchor is None and r.term:kind='loop_unconfirmed'
 if k in tags.index:
    tag=tags.loc[k];kind=tag.type
    assert r.loss and tag.needle in text,k
    pos=(text.rindex(tag.needle) if k=='ext_00498_Q' else text.index(tag.needle))+tag.needle.index(tag.pivot)
    if kind=='syntax':
        cc=re.findall(r'```(?:python3?|py)?\s*\n(.*?)```',text.split('</think>')[-1],re.S)[-1]
        try:ast.parse(cc)
        except SyntaxError as e:assert tag.needle in e.text
        else:raise ValueError(k)
    # Byte-accurate span, including tokens that split a multibyte character.
    pieces=[tk.decode([i],skip_special_tokens=False) for i in t]
    if ''.join(pieces)==text:
        ends=np.cumsum([len(s) for s in pieces])
        left=int(np.searchsorted(ends,pos,side='right'));right=int(np.searchsorted(ends,pos+len(tag.pivot)-1,side='right'))
    else:
        def find(p):
            lo,hi=0,len(t)
            while hi-lo>1:
                mid=(lo+hi)//2
                if len(tk.decode(t[:mid],skip_special_tokens=False).rstrip("\ufffd"))<=p:lo=mid
                else:hi=mid
            return lo
        left=find(pos);right=find(pos+len(tag.pivot)-1)
    while left>0 and tk.decode(t[:left],skip_special_tokens=False).endswith('\ufffd'):left-=1
    assert tag.pivot in tk.decode(t[left:right+1],skip_special_tokens=False),(k,tag.pivot,t[left:right+1])
    anchor=left
 row=dict(tag=k,uid=r.uid,q=r.quant,bench=r.bench,loss=r.loss,kind=kind,length=r.length,bf_len=r.bf_len,anchor=anchor)
 if anchor is not None:
    block=bs[k]+32*((anchor-bs[k])//32)
    row.update(block=block,block_id=(block-bs[k])//32+1,offset=anchor-block)
    row['suffix_length']=r.length-anchor
    if kind=='loop':row['period']=period
    else:
        row['last']=right
        row['reason']=tag.reason
        row['excerpt']=tk.decode(t[max(0,left-16):right+13])
        row['span_blocks']=1+(right-block)//32
        row['stage']='output' if '</think>' in text[:pos] else 'reason'
        raw=[json.loads(i) for i in gzip.decompress(z.read('traces/'+k+'.jsonl.gz')).splitlines()]
        assert len(raw)==r.gates
        for e in raw:
            if not block<=e['block']<=right:continue
            for i,pos0 in enumerate(e['hidden']):
                off=e['block']+pos0
                if left<=off<=right:
                    qt=e['tokens'][i];bt=e['bf_tokens'][i]
                    events.append(dict(tag=k,uid=r.uid,block=e['block'],step=e['step'],n=e['n'],abs_pos=off,q_chosen=e['qpos']==pos0,bf_chosen=e['bfpos']==pos0,changed=qt!=bt,kind=e['kind'],q=tk.decode([qt]),bf=tk.decode([bt]),final=tk.decode([t[off]]),q_token=qt,bf_token=bt,committed=t[off]))
 out.append(row)
a=pd.DataFrame(out)
a.to_csv('cases.csv',index=False)
pd.DataFrame(events).to_csv('at_token.csv',index=False)
print(a.groupby(['kind','q']).size().unstack())
print(pd.DataFrame(events).query('q_chosen or changed').to_string(index=False)[:1950])
