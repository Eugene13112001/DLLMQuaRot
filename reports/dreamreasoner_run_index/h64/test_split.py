from split64 import *
u=Path('../omni_cpu')
o=build(list(map(json.loads,(u/'test.jsonl').read_bytes().splitlines())),list(csv.DictReader((u/'by_problem.csv').open(encoding='utf-8-sig'))),read(Path('../omni_pilot30/ids.json')),read(Path('../h23_lcb/v6/tasks.json')),['placeholderAIME']*90,[{'problem':'placeholderMATH'}]*500)
print(collections.Counter((x['ds'],x['split']) for x in o['plan'] if x['pilot']),len(o['reject']))

