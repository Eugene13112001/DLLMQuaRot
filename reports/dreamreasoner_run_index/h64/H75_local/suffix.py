from pathlib import Path
src=Path('train.py').read_text()
src=src[:src.index('for stage,k in')]+"""for stage,k in [('second',2),('third',3)]:
"""+src[src.index(' ids=np.flatnonzero'):]
src=src.replace("in ['h17','runner']","in ['h17']").replace("int(stage=='future')","(k-1)")
for name in ['metrics.csv','splits.csv','features','targets','models','predictions']:
 src=src.replace("'"+name+"'","'suffix_"+name+"'")
exec(src)
