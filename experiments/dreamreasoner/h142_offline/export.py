"""Export deployment weights of C, then run the compact package in a clean folder."""
import zipfile,tempfile,hashlib,sys,subprocess
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent
P=Path.home()/'Downloads'/'H142_C.zip'
with tempfile.TemporaryDirectory() as d:
 d=Path(d)
 with np.load(D/'models.npz',allow_pickle=False) as w:
  z={k:w[k] for k in w.files if '_-1_' in k and '_all_' in k and k.endswith(('_C','_s','_c'))}
  assert len(z)==36
  np.savez_compressed(d/'models.npz',**z)
 with zipfile.ZipFile(P,'w',compression=zipfile.ZIP_DEFLATED) as a:
  a.write(d/'models.npz','models.npz')
  for f in ('prepare.py','predict.py','runtime.json','demo.jsonl','README.md'):a.write(D/f,f)
 with zipfile.ZipFile(P) as a:
  assert a.testzip() is None
  a.extractall(d/'replay')
 for src in ('both','Q','K'):
  def run(path):return subprocess.check_output([sys.executable,'-B',str(path/'predict.py'),'--source',src],input=(D/'demo.jsonl').read_bytes())
  assert run(d/'replay')==run(D)
P.with_suffix('.zip.sha256').write_text(hashlib.sha256(P.read_bytes()).hexdigest()+'  '+P.name+'\n')
print('compact verified',P,P.stat().st_size)
