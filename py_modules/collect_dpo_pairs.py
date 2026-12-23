import argparse
import time
from pathlib import Path
from common import *
from pairs import make_pairs

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="runs/main")
    p.add_argument("--batch", type=int, default=4, help="questions per batch; 4 completions each")
    a = p.parse_args()
    root = Path(a.run)
    tasks = read_rows(root / "subset.jsonl", "id")
    freeze_config(root / "config.json", config())
    freeze_config(root / "collection_config.json", dict(batch=a.batch, subset=digest(root/"subset.jsonl")))
    path = root / "dpo_generations.jsonl"
    seen = read_rows(path) if path.exists() else []
    # Atomic whole-file writes, deterministic batch seeding; only complete batches are committed.
    if len(seen) % (4*a.batch) and len(seen) != 4*len(tasks):
        raise RuntimeError("Unexpected incomplete saved batch")
    expected = [(t["id"], i) for t in tasks for i in range(4)]
    if [(r["id"],r["sample"]) for r in seen] != expected[:len(seen)]:
        raise RuntimeError("Collection order or budget mismatch")
    stats = root / "collection_stats.json"
    previous = read_json(stats) if stats.exists() else dict(seconds=0,peak_memory_gb=0)
    elapsed=previous["seconds"]
    if len(seen) < len(expected):
        tok, model = tokenizer(), load_model()
        import torch
        torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        for i in range(len(seen)//4, len(tasks), a.batch):
            batch = tasks[i:i+a.batch]
            seed_everything(SEED+i)
            predictions = generate(model, tok, [r["question"] for r in batch], sample=True, k=4)
            for j, t in enumerate(batch):
                for s in range(4):
                    pred = predictions[4*j+s]
                    seen.append(dict(id=t["id"], sample=s, **pred,
                        correct=int(is_correct(pred["text"],t["answer"])), generation_seed=SEED+i,
                        generation_parameters=SAMPLE_KW))
            write_rows(path, seen)
            write_json(stats, dict(seconds=elapsed+time.monotonic()-start,
                                   peak_memory_gb=max(previous["peak_memory_gb"],torch.cuda.max_memory_allocated()/2**30),
                                   generations=len(seen)))
            print(f"{len(seen)}/{len(expected)} completions", flush=True)
    pairs, counts = make_pairs(tasks, seen)
    write_rows(root / "pairs.jsonl", pairs)
    write_json(root / "pair_stats.json", counts)
    print(counts)
    if not pairs:
        raise RuntimeError("No mixed groups; inspect collection.")
if __name__ == "__main__":
    main()
