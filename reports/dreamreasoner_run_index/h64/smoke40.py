from pathlib import Path
import tempfile,subprocess
bash='C:/Program Files/Git/bin/bash.exe'
cmd=Path('H64-40GiB-ext1.txt').read_text()
subprocess.run([bash,'-n','H64-40GiB-ext1.txt'],check=True)
compile(cmd.split("<<'PY'\n")[1].split('\nPY\n')[0],'switch','exec')
q=Path('dispatch.sh').read_text().replace('57344','40960').replace('56 GiB','40 GiB')
subprocess.run([bash,'-n'],input=q,text=True,check=True)
stub="""
sleep(){ :; }
flock(){ return 0; }
timeout(){
 case "$*" in
   *" -i GPU-4 "*) echo '4, 40960, Default';;
   *" -i GPU-5 "*) echo '5, 40000, Default';;
   *" -i GPU-6 "*) echo '6, 42000, Default';;
   *) printf '%s\\n' '7, GPU-7, 119000, Default' '2, GPU-2, 90000, Exclusive_Process' '5, GPU-5, 80000, Default' '6, GPU-6, 42000, Default' '4, GPU-4, 40960, Default' '3, GPU-3, 40959, Default';;
 esac
}
fake(){
 if [[ $* == *" check" ]]; then return 0; fi
 echo "$CUDA_VISIBLE_DEVICES" >> events
 if [[ "$CUDA_VISIBLE_DEVICES" == GPU-6 ]]; then echo "CUDA out of memory";return 1;fi
 touch FINISHED
}
"""
with tempfile.TemporaryDirectory() as d:
 w=Path(d)
 (w/'plan.json').write_text('[]')
 r=subprocess.run([bash,'-s','--','fake','.','a','r','.'],input=stub+q,cwd=d,timeout=12,text=True,capture_output=True)
 print(r.stdout,r.stderr)
 assert (w/'events').read_text().split()==['GPU-6','GPU-4'] and r.returncode==0
