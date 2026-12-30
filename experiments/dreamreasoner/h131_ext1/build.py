from pathlib import Path
import base64,zipfile,io,json,hashlib,csv
D=Path(__file__).resolve().parent
P=Path.home()/'Downloads'
H=D.parent/'h131_offline'
s=H/'training_inputs'
def sha(b):return hashlib.sha256(b).hexdigest()
def rows(f):return list(csv.DictReader((H/f).read_text().splitlines()))
states={a['state']:a['sha'] for a in rows('plan_states.csv')}
plan=[]
for a in rows('pilot.csv'):
    j={k:a[k] for k in ('uid','mode','key','kind','prefix','exact','trace_sha','state','bf')}
    j.update({k:int(a[k]) for k in ('n','block','step','A','B','tokA','tokB','quartet')})
    j.update(id=a['job'],vec_sha=states[j['state']])
    plan.append(j)
assert len(plan)==256
raw=io.BytesIO()
with zipfile.ZipFile(raw,'w') as z:
    def add(name,b):
        z.writestr(zipfile.ZipInfo(name),b,compress_type=zipfile.ZIP_DEFLATED,compresslevel=9)
    for name in ['worker.py','queue.sh']:add(name,(D/name).read_bytes().replace(b'\r\n',b'\n'))
    for name in ['prompts.json','protocol.json']:add(name,(s/name).read_bytes())
    engine=(P/'dream_h64_pilot100_4x32_24576_v1'/'engine64.py').read_bytes()
    assert sha(engine)==json.loads((s/'protocol.json').read_bytes())['engine']
    add('engine64.py',engine)
    add('plan.json',json.dumps(plan,separators=(',',':')).encode())
b=raw.getvalue()
cmd=(D/'launch.in').read_text().replace('@SHA@',sha(b)).replace('@PAYLOAD@','\n'+base64.encodebytes(b).decode())
for ext in ['sh','txt']:(P/('H131_Pilot_ext1.'+ext)).write_bytes(cmd.encode())
print(len(cmd),sha(cmd.encode()))
