"""Pure Python deterministic pair selection; no generation or reference solutions."""
from collections import defaultdict, Counter
from common import format_ok, is_correct

def make_pairs(tasks, generations, k=4):
    grouped = defaultdict(list)
    refs = {r["id"]: r for r in tasks}
    for r in generations:
        if r["id"] not in refs or r["correct"] != int(is_correct(r["text"], refs[r["id"]]["answer"])):
            raise ValueError("Invalid generated candidate")
        grouped[r["id"]].append(r)
    counts = Counter(all_correct=0, all_wrong=0, mixed=0, correct=0, wrong=0,
                     tasks=len(tasks), generations=len(generations), pairs=0)
    pairs = []
    for task in tasks:
        rows = grouped[task["id"]]
        if len(rows) != k or {r["sample"] for r in rows} != set(range(k)):
            raise ValueError(f"Incomplete or duplicated group {task['id']}")
        good = [r for r in rows if r["correct"]]
        bad = [r for r in rows if not r["correct"]]
        counts.update(correct=len(good), wrong=len(bad))
        if not good:
            counts["all_wrong"] += 1
            continue
        if not bad:
            counts["all_correct"] += 1
            continue
        counts["mixed"] += 1
        # Prefer single final marker and some reasoning, then concise length.
        chosen = max(good, key=lambda r: (format_ok(r["text"]),
                      len(r["text"].split("####")[0].split()) >= 5, not r["truncated"], -r["tokens"]))
        # Retain format errors for roughly half of mixed groups when available.
        prefer_format_error = len(pairs) % 2 == 0
        rejected = max(bad, key=lambda r: (format_ok(r["text"]) != prefer_format_error,
                       len(r["text"].split("####")[0].split()) >= 5, not r["truncated"], -abs(r["tokens"]-chosen["tokens"])))
        pairs.append(dict(id=task["id"], question=task["question"], chosen=chosen["text"],
                          rejected=rejected["text"], chosen_sample=chosen["sample"],
                          rejected_sample=rejected["sample"], chosen_tokens=chosen["tokens"],
                          rejected_tokens=rejected["tokens"], chosen_ids=chosen["token_ids"],
                          rejected_ids=rejected["token_ids"]))
    counts["pairs"] = len(pairs)
    return pairs, dict(counts)
