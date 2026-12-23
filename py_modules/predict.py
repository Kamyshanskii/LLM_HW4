import argparse
import time
from pathlib import Path
from common import *

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--adapter", required=True)
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    rows = read_rows(a.input, "id")
    if a.limit is not None:
        rows = rows[:a.limit]
    output = Path(a.output)
    raw = Path(str(output)+".details.jsonl")
    meta = Path(str(output)+".config.json")
    adapter_path=Path(a.adapter)
    adapter_hashes={p.name:digest(p) for p in adapter_path.glob("adapter_*") if p.is_file()} if adapter_path.is_dir() else {}
    freeze_config(meta, dict(**config(), adapter=a.adapter, adapter_hashes=adapter_hashes, input_sha256=digest(a.input),
                             batch=a.batch, limit=a.limit))
    results = read_rows(raw, "id") if raw.exists() else []
    if [r["id"] for r in results] != [r["id"] for r in rows[:len(results)]]:
        raise RuntimeError("Existing prediction file does not match input")
    if len(results) < len(rows):
        seed_everything()
        import torch
        model, tok = load_model(a.adapter), tokenizer()
        torch.cuda.reset_peak_memory_stats()
        stats_path=Path(str(output)+".stats.json")
        prev=read_json(stats_path) if stats_path.exists() else dict(seconds=0,peak_memory_gb=0)
        start=time.monotonic()
        for i in range(len(results), len(rows), a.batch):
            batch = rows[i:i+a.batch]
            for r, pred in zip(batch, generate(model,tok,[x["question"] for x in batch])):
                results.append(dict(id=r["id"], **pred))
            write_rows(raw,results)
            write_json(stats_path,dict(seconds=prev["seconds"]+time.monotonic()-start,
                       peak_memory_gb=max(prev["peak_memory_gb"],torch.cuda.max_memory_allocated()/2**30),
                       n=len(results),gpu=torch.cuda.get_device_name(0)))
            print(f"{len(results)}/{len(rows)}", flush=True)
    write_rows(output,[{k:r[k] for k in ("id","text","answer")} for r in results])
    print(f"Saved {len(results)} predictions")
if __name__ == "__main__":
    main()
