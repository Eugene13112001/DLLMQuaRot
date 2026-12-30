"""Optional local extraction from the end of the inventory. No worker changes original archives."""
from extract import I,O,scan,os
from concurrent.futures import ProcessPoolExecutor
def chunk(key):
    path=O/'parts'/(key+'.csv.gz')
    if path.exists():return
    r=next(I[I.key==key].itertuples())
    f,_=scan(r)
    tmp=path.with_suffix('.wip')
    f.to_csv(tmp,index=False,compression={'method':'gzip','compresslevel':1},float_format='%.10g')
    if not path.exists():tmp.replace(path)
    else:tmp.unlink()
if __name__=='__main__':
    (O/'parts').mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=5) as pool:
        for i,k in enumerate(pool.map(chunk,I.sort_values(['src','key']).key.tolist()[::-1]),1):
            if i%50==0:print('Reverse extraction',i,flush=True)
