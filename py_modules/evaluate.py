"""Run full dev evaluation, select DPO using dev only, then generate test."""
import argparse
import subprocess
import sys
from pathlib import Path
from common import read_json, write_json, read_rows, format_ok
from score import score

def launch(adapter,inp,out,batch=16):
    subprocess.run([sys.executable,"predict.py","--adapter",str(adapter),
                    "--input",str(inp),"--output",str(out),"--batch",str(batch)],check=True)

def dev_metrics(path,refs):
    rows=read_rows(path,"id")
    details=read_rows(str(path)+".details.jsonl","id")
    if [r["id"] for r in rows] != [r["id"] for r in refs] or [r["id"] for r in details]!=[r["id"] for r in rows]:
        raise RuntimeError("Incomplete or unordered dev predictions")
    result=score(rows,refs)
    return dict(accuracy=result["accuracy"], answer_share=result["answer_share"],
                mean_answer_tokens=sum(r["tokens"] for r in details)/len(details),
                truncation_rate=sum(r["truncated"] for r in details)/len(details),
                strict_format_share=sum(format_ok(r["text"]) for r in rows)/len(rows))

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--run",default="runs/main")
    p.add_argument("--mode",choices=["base","dev","test"],required=True)
    p.add_argument("--batch",type=int,default=16)
    a=p.parse_args()
    root=Path(a.run)
    refs=read_rows("data/dev.jsonl","id")
    if a.mode=="base":
        launch("none","data/dev.jsonl",root/"dev_answers_base.jsonl",a.batch)
        print(dev_metrics(root/"dev_answers_base.jsonl",refs))
        return
    adapters={name:root/name/"adapter" for name in ("dpo","dpo_beta03","grpo")}
    if a.mode=="dev":
        launch("none","data/dev.jsonl",root/"dev_answers_base.jsonl",a.batch)
        for name,path in adapters.items():
            if not (root/name/"summary.json").exists():
                raise RuntimeError(f"Training not finished: {name}")
            launch(path,"data/dev.jsonl",root/f"dev_answers_{name}.jsonl",a.batch)
        metrics={name:dev_metrics(root/f"dev_answers_{name}.jsonl",refs)
                 for name in ("base",*adapters)}
        write_json(root/"dev_metrics.json",metrics)
        best=max(("dpo","dpo_beta03"),key=lambda n:(metrics[n]["accuracy"],metrics[n]["answer_share"],n=="dpo"))
        write_json(root/"selection.json",dict(best_dpo=best,criterion="dev accuracy, then answer_share, then beta=0.1"))
        print(metrics)
        print("Selected:",best)
    else:
        best=read_json(root/"selection.json")["best_dpo"]
        for name,adapter in (("base","none"),("dpo",adapters[best]),("grpo",adapters["grpo"])):
            launch(adapter,"data/test_inputs.jsonl",root/f"test_answers_{name}.jsonl",a.batch)
if __name__=="__main__":
    main()
