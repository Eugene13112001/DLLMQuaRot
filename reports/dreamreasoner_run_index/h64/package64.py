from pathlib import Path
import subprocess,shutil
def get(n):return Path(n).read_text(encoding='utf8').rstrip()+'\n'
s=get('prefix.sh')
for n in ['sources.py','split64.py','pilot64.py','watch64.py','dispatch.sh']:
 name=n if n!='dispatch.sh' else 'queue64.sh'
 s+=f"put64 {name} <<'END64'\n"+get(n)+'END64\n'
s+=get('suffix.sh')
p=Path('H64-pilot100-ext1.txt')
p.write_bytes(s.encode())
for f in [p,'dispatch.sh']:
 subprocess.run(['C:/Program Files/Git/bin/bash.exe','-n',str(f)],check=True)
for f in ['sources.py','split64.py','pilot64.py','watch64.py','read64.py']:compile(get(f),f,'exec')
assert 'H64_TMP' not in s and '/h64.py"' not in s
shutil.copyfile(p,Path.home()/'Downloads'/p.name)
print(p,p.stat().st_size)

