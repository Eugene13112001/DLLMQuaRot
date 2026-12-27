import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path
from statistics import fmean

def write_csv(path, records):
    if not records:
        return
    temp = path.with_suffix(".tmp")
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(temp, "wt", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    temp.replace(path)

class Reports:
    def __init__(self, root):
        self.root = root
        self.items = []
        self.blocks = defaultdict(lambda: [0]*8)

    def add(self, task, ref, bf, qm, after, scorer):
        i = task["id"]
        gold = task["gold"]
        year = task["year"]
        if (not bf["matches_reference"] or bf["token_ids"] != ref["token_ids"]
                or not len(qm["token_ids"]) == qm["qumix_tokens"]
                or qm["bf16_nfe"] != ref["nfe"] or qm["bf16_tokens"] != ref["gen_tokens"]):
            raise ValueError(f"Invalid matched result {i}")
        a, b = qm["bf16_nfe"], qm["qumix_nfe"]
        u, v = qm["bf16_tokens"], qm["qumix_tokens"]
        pred = scorer(bf["text"],after)
        if (pred, scorer(qm["text"], after)) != (qm["bf16_pred"], qm["qumix_pred"]):
            raise ValueError(f"Scorer mismatch {i}")
        self.items.append(dict(year=year,part=task["part"],number=task["number"],id=i,
            accepted_answers=",".join(map(str,gold)), bf16_pred=pred,qumix_pred=qm["qumix_pred"],
            bf16_correct=int(pred in gold),qumix_correct=int(qm["qumix_pred"] in gold),
            bf16_tokens=u,qumix_tokens=v,delta_tokens=v-u,bf16_nfe=a,qumix_nfe=b,
            delta_nfe=b-a,tax_pct=100*(b-a)/a, bf16_eos=ref["eos"],qumix_eos=qm["eos"],
            diagnostic_calls_qumix=qm["diagnostic_calls"]))
        records=[]
        for trajectory, obj, length in (("bf16",bf,u),("qumix",qm,v)):
            probes={p["block_offset"]:p for p in obj["probes"]}
            if len(probes)!=len(obj["probes"]): raise ValueError(f"Duplicate probe {i}")
            if trajectory=="bf16":
                sealed=set(obj["sampled_blocks"])
                visited=set(obj["visited_blocks"])
            else:
                sealed={x["offset"] for x in qm["blocks"] if x["denoise_steps"]}
                visited=sealed
            starts=set(range(-(bf["prompt_tokens"]%32), length, 32)) if length else set()
            if not set(probes)<=starts: raise ValueError(f"Unexpected block alignment {i}")
            for j,offset in enumerate(sorted(starts),1):
                p=probes.get(offset)
                status=("paired" if p else "no_eligible_pair" if offset in sealed else
                        "no_store_snapshot" if offset in visited else "no_denoise_snapshot")
                for stage in ("early","late"):
                    row=dict(year=year,part=task["part"],number=task["number"],id=i,
                        trajectory=trajectory,block=j,start=max(0,offset),end=min(offset+32,length),
                        stage=stage,status=status,offset=None,fill=None,original=None,bf_top=None,
                        qumix_top=None,bf_p=None,qumix_p=None)
                    counts=[1,0,0,0,0,0,0,0.]
                    if p:
                        x,y=p[stage+"_bf16"],p[stage+"_qumix"]
                        t=p["token"]
                        restored=x["top"]==t
                        both=restored and y["top"]==t
                        risk=both and x["p"]>=.9
                        row.update(offset=p["offset"],fill=p[stage+"_fill"],original=t,
                            bf_top=x["top"],qumix_top=y["top"],bf_p=x["p"],qumix_p=y["p"])
                        counts=[1,1,int(restored),int(restored and not both),int(both),
                                int(risk),int(risk and y["p"]<.9),100*(x["p"]-y["p"]) if both else 0.]
                    for cohort in (str(year),"ALL"):
                        acc=self.blocks[cohort,trajectory,j,stage]
                        for k,num in enumerate(counts): acc[k]+=num
                    records.append(row)
        write_csv(self.root/f"blocks_{i}.csv.gz",records)

    def flush(self):
        if not self.items:return
        write_csv(self.root/"per_id.csv",self.items)
        rows=[]
        for year in ["ALL"]+sorted({str(r["year"]) for r in self.items}):
            group=[r for r in self.items if year=="ALL" or str(r["year"])==year]
            totals={k:sum(r[k] for r in group) for k in ("bf16_correct","qumix_correct","bf16_nfe","qumix_nfe","bf16_tokens","qumix_tokens")}
            z=totals
            rows.append(dict(year=year,n=len(group),**z,
                bf16_accuracy_pct=100*z["bf16_correct"]/len(group),
                qumix_accuracy_pct=100*z["qumix_correct"]/len(group),
                delta_accuracy_pp=100*(z["qumix_correct"]-z["bf16_correct"])/len(group),
                tax_pct=100*(z["qumix_nfe"]/z["bf16_nfe"]-1),
                mean_delta_nfe=(z["qumix_nfe"]-z["bf16_nfe"])/len(group),
                bf16_mean_tokens=z["bf16_tokens"]/len(group),qumix_mean_tokens=z["qumix_tokens"]/len(group),
                bf16_nfe_per100=100*z["bf16_nfe"]/max(1,z["bf16_tokens"]),
                qumix_nfe_per100=100*z["qumix_nfe"]/max(1,z["qumix_tokens"])))
        write_csv(self.root/"summary.csv",rows)
        blocks=[]
        for (year,traj,j,stage),(n,nprobe,nr,ch,both,risk,down,loss) in sorted(self.blocks.items()):
            blocks.append(dict(year=year,trajectory=traj,block=j,stage=stage,reached=n,
                probed=nprobe,bf_restored=nr,changed=ch,changed_pct=100*ch/nr if nr else None,
                both_restored=both,mean_loss_pp=loss/both if both else None,
                at_risk=risk,down=down,down_pct=100*down/risk if risk else None))
        write_csv(self.root/"by_block.csv",blocks)
