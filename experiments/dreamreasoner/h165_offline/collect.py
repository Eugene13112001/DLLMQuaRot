"""H165. Read H160/161 frozen inputs, never run solution text."""
from pathlib import Path
import pandas as pd,numpy as np,orjson as js,gzip,re,hashlib,sys
from collections import Counter,defaultdict
from tokenizers import Tokenizer
from functools import lru_cache

if not __debug__:raise RuntimeError('Assertions required')
src=Path(__file__).resolve().parent
base=Path.cwd()/'out'
D=base/'h165_offline'
D.mkdir(parents=True,exist_ok=True)
refs={}
def source(i,name):
    folder=base/f'h{i}_offline'
    f=folder/name
    h=hashlib.sha256(f.read_bytes()).hexdigest()
    if i in (160,161,164):
        assert h=={l[66:]:l[:64] for l in (folder/'SHA256.txt').read_text(encoding='utf-8-sig').splitlines()}[name]
    refs[str(i)+'/'+name]=h
    return f
def table(i,name):return pd.read_csv(source(i,name),low_memory=False)
def lines(i,name):
    with gzip.open(source(i,name+'.jsonl.gz')) as h:
        for line in h:yield js.loads(line)
def save(x,name):
    pd.DataFrame(x).to_csv(D/name,index=False,lineterminator='\n',float_format='%.10g',
        compression=dict(method='gzip',mtime=0,compresslevel=3) if name.endswith('.gz') else None)
def around(s,p,q,pad=110):return ' '.join(s[max(0,p-pad):q+pad].split())

# Consciously separate stated intent from disagreement/revision, no hit for a lone Wait.
intent=re.compile(r"\b(?:double[ -]?check|cross[ -]?check|sanity[ -]?check|re[ -]?(?:check|calculate|compute|evaluate|count|examine)|verif(?:y|ying)|check(?:ing)?|test (?:this|that|with|whether|if|our|the|for|a|small|some)|let[’']s (?:redo|revisit|go back)|go back to|reconsider)\b",re.I)
conflict=re.compile(r"\b(?:contradict(?:ion|s|ory)?|inconsistent|inconsistency|incorrect|mistak(?:e|en|enly)|mis(?:sed|counted|calculated|read|interpreted)|wrong|doesn[’']t match|does not match|something (?:off|is off)|cannot be right|can[’']t be right|not correct|should have been)\b",re.I)
revision=re.compile(r"\b(?:(?:I|we) (?:made (?:a|an) (?:mistake|error)|(?:must have |have )?(?:miscounted|miscalculated|misread|misinterpreted|forgot|mistakenly)|(?:was|were) wrong)|(?:earlier|previous|original|initial|above) [^.!?\n]{0,62}?\b(?:wrong|incorrect|mistake|error)|(?:that|this|it|I)(?:['’]s| (?:is|was|am)) (?:wrong|incorrect)|(?:that|this|it) should (?:be|have been) [−\d-])\b",re.I)
candidate=re.compile(r'\\boxed\s*\{\s*(\d{1,3})\s*\}|\b(?:final\s+)?answer(?:\s+(?:is|should be|would be|must be|will be|equals|=))?[\s:=]*[\\($* ]{0,6}(\d{1,3})(?![\w/*^+%−√-]|[.,]\d|\s*[+*/=−×^%√\-]|\s*\\(?:cdot|times|frac|sqrt))',re.I)
def main():
    u=table(161,'all.csv.gz')
    assert len(u)==u.key.nunique()==3744 and u.primary.sum()==1068
    cat=table(160,'catalog.csv').set_index('sha')
    gold={'aime/'+str(v['id']):int(v['gold'][0]) for v in js.loads(source(86,'aime.json').read_bytes())['rows'] if len(v['gold'])==1}
    T=dict(lines(161,'texts'))
    keys=set(u.Adig)|set(u.Bdig)
    sub=set(u.A_sha)|set(u.B_sha)
    assert len(keys)==1410 and len(sub)==1496
    tk=Tokenizer.from_file(str(source(150,'tokenizer.json')))
    assert refs['150/tokenizer.json']=='b2f85729378b484c6e835481e4a21c887aa3e53139070d5efea962c2f9ab2866'
    keep=list(range(33,127))+list(range(161,173))+list(range(174,256))
    rem=[i for i in range(256) if i not in keep]
    dec=dict(zip(map(chr,keep+list(range(256,256+len(rem)))),keep+rem))
    @lru_cache(None)
    def raw(i):return bytes(dec[c] for c in tk.id_to_token(i))
    terms=[];candidates=[];meta=[];data={};seq={}
    for h,x in lines(160,'sequences'):
        if h not in sub:continue
        row=cat.loc[h]
        g=row.digest
        assert hashlib.sha256(js.dumps(x)).hexdigest()==g
        if g in seq:continue
        seq[g]=np.array(x,np.int32)
        s=T[g];z=s.partition('</think>')[0]
        bs=[raw(i) for i in x]
        assert b''.join(bs).decode(errors='replace')==s
        cum=np.cumsum([len(v) for v in bs])
        def pos(p):return int(cum.searchsorted(len(s[:p].encode()),side='right'))
        length=pos(len(z)) if len(z)<len(s) else len(x)
        assert len(z)<len(s) or length==len(x)
        data[g]=dict(draft=length)
        uid=row.uid
        tags={};hits=[]
        for tag,rx in [('check',intent),('doubt',conflict),('retract',revision)]:
            found=list(rx.finditer(z))
            tags[tag]=np.array([pos(m.start()) for m in found],dtype=int)
            for m,ix in zip(found,tags[tag]):
                terms.append(dict(digest=g,uid=uid,tag=tag,token=ix,char=m.start(),phrase=m[0],passage=around(s,m.start(),m.end())))
        if uid.startswith('aime/'):
            assert uid in gold
            for m in candidate.finditer(z):
                num=int(m[1] or m[2])
                hits.append((pos(m.start()),num))
                candidates.append(dict(digest=g,uid=uid,token=hits[-1][0],char=m.start(),num=num,gold=gold[uid],
                    hit=int(num==gold[uid]),phrase=m[0],passage=around(s,m.start(),m.end(),175)))
        tags['answer']=hits
        data[g].update(tags)
        meta.append(dict(digest=g,uid=uid,draft=length,tokens=len(x),closed=int(len(z)<len(s)),gold=gold.get(uid),
            n_check=len(tags['check']),n_doubt=len(tags['doubt']),n_retract=len(tags['retract']),n_answer=len(hits),
            first=hits[0][1] if hits else None,last=hits[-1][1] if hits else None,distinct=len(set(n for _,n in hits)),tail=' '.join(s[-155:].split())))
        if len(seq)%300==0:print('Verified',len(seq),flush=True)
    assert set(seq)==keys
    save(terms,'markers.csv.gz');save(candidates,'proposals.csv');save(meta,'texts.csv')
    zz=[]
    for r in u.itertuples():
        assert r.aligned and r.kind in ['Mixed','Pure','unknown']
        for k in 'AB':
            h=getattr(r,k+'_sha')
            assert cat.loc[h,'digest']==getattr(r,k+'dig') and cat.loc[h,'uid']==r.uid and cat.loc[h,'mode']==r.mode
        x,y=seq[r.Adig],seq[r.Bdig];n=min(len(x),len(y));dif=np.flatnonzero(x[:n]!=y[:n])
        assert r.different==(int(dif[0]) if len(dif) else n if len(x)!=len(y) else -1)
        assert np.array_equal(x[:max(0,r.bl)],y[:max(0,r.bl)])
        start=r.bl+32
        assert start>=1
        limit=min(data[r.Adig]['draft'],data[r.Bdig]['draft'],r.A_start,r.B_start)
        item=dict(key=r.key,start=start,available=max(0,limit-start))
        for side in 'AB':
            g=getattr(r,side+'dig')
            z=data[g];stop=min(z['draft'],getattr(r,side+'_start'))
            for label,lo,hi in [('pre',max(0,r.bl-512),max(0,r.bl)),('w128',start,start+128),
                    ('w512',start,start+512),('w2048',start,start+2048),('equal',start,limit),
                    ('diff',max(start,r.different+1),max(start,r.different+1)+512),('full',start,stop)]:
                valid=(hi>lo and (hi<=limit if label!='full' else hi<=stop) and (label!='diff' or r.different>=0))
                prefix=side+'_'+label+'_'
                masks={k:v[(v>=lo)&(v<hi)] for k,v in z.items() if k in ('check','doubt','retract')}
                for k,idx in masks.items():
                    item[prefix+k]=int(len(idx)>0) if valid else None
                    item[prefix+k+'_n']=len(idx) if valid else None
                # Disagreement within 96 tokens of an explicit verification phrase (either order).
                item[prefix+'linked']=int(any(np.any(np.abs(masks['doubt']-p)<=96) for p in masks['check'])) if valid else None
            hits=[(p,v) for p,v in z['answer'] if start<=p<stop]
            item[side+'_proposal']=hits[0][1] if hits else None
            item[side+'_proposal_pos']=hits[0][0] if hits else None
            item[side+'_proposal_hit']=int(hits[0][1]==gold[r.uid]) if hits else None
            item[side+'_changed_proposal']=int(any(v!=hits[0][1] for p,v in hits)) if hits else None
            item[side+'_after_proposal_check']=int(np.any((z['check']>hits[0][0])&(z['check']<stop))) if hits else None
        zz.append(item)
    s=u.merge(pd.DataFrame(zz),on='key',validate='one_to_one')
    save(s,'branches.csv.gz')
    print('Branches',len(s),'markers',len(terms),'proposals',len(candidates))
    print(s.loc[s.primary].groupby(['mode','kind'])[['A_w512_check','B_w512_check','A_w512_doubt','B_w512_doubt']].mean())
    (D/'collect.json').write_bytes(js.dumps(refs))
if __name__=='__main__':main()
