from common import *
from tokenizers import Tokenizer
dec=Tokenizer.from_file(str(src(100,'tokenizer.json')))
m={}; pdbl=pd.read_csv(D/'pairs.csv').bl.values
for s in map(js.loads,gzip.open(D/'snapshot.jsonl.gz')):
    off=min(32,int(pdbl[s['row']]))
    for k in ('x','y'):
        x=s[k][off:off+32]
        assert len(x)==32
        m[','.join(map(str,x))]=dec.decode(x,skip_special_tokens=False)
(D/'block_text.json').write_bytes(js.dumps(m))
