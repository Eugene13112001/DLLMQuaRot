from extract import *
import time
p=Path.home()/'Downloads/h35.zip'
for i in range(300):
 if zipfile.is_zipfile(p):
  print(p.stat().st_size,sha(p));run('H35',p);break
 if i%10==0:print('downloading',p.stat().st_size)
 time.sleep(3)
else:raise TimeoutError
