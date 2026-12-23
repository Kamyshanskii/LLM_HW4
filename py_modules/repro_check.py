"""Fresh inference on a seeded test subset, without gold labels or changing saved answers."""
import argparse
import random
from pathlib import Path
from common import SEED, read_rows, write_rows, write_json
from score import extract_answer, same_number
from evaluate import launch


def compare_predictions(pred, reference):
    ref = {r["id"]: r for r in reference}
    if not pred or any(r["id"] not in ref for r in pred):
        raise ValueError("Invalid prediction IDs")
    counts = dict(matched=0, both_missing=0, one_missing=0, different_numbers=0)
    for r in pred:
        a, b = extract_answer(r["text"]), extract_answer(ref[r["id"]]["text"])
        if r["answer"] != a or ref[r["id"]]["answer"] != b:
            raise ValueError("Stored answer does not match output text")
        key = ("both_missing" if a is None and b is None else
               "one_missing" if a is None or b is None else
               "matched" if same_number(a, b) else "different_numbers")
        counts[key] += 1
    n = len(pred)
    numeric_pairs = counts["matched"] + counts["different_numbers"]
    return dict(**counts, n=n, share=counts["matched"]/n,
                agreement_including_null=(counts["matched"]+counts["both_missing"])/n,
                conditional_numeric_agreement=counts["matched"]/numeric_pairs if numeric_pairs else None)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="runs/repro_final")
    p.add_argument("--n", type=int, default=128)
    p.add_argument("--weights", default="weights")
    p.add_argument("--reference", default=".")
    a = p.parse_args()
    root = Path(a.out)
    target = read_rows("data/test_inputs.jsonl", "id")
    if not 1 <= a.n <= len(target):
        raise ValueError("Invalid sample size")
    indices = sorted(random.Random(SEED+1).sample(range(len(target)), a.n))
    sample = [target[i] for i in indices]
    path = root/"repro_inputs.jsonl"
    # If interrupted, the same subset and identical predictor config can resume.
    if path.exists() and read_rows(path, "id") != sample:
        raise RuntimeError("Choose a fresh --out for a different subset")
    write_rows(path, sample)
    stats = {}
    for name in ("dpo", "grpo"):
        reference = read_rows(Path(a.reference)/f"test_answers_{name}.jsonl", "id")
        if [r["id"] for r in reference] != [r["id"] for r in target]:
            raise RuntimeError("Incomplete original test file")
        out = root/f"repro_{name}.jsonl"
        adapter = Path(a.weights)/name/"adapter"
        launch(adapter, path, out)
        pred = read_rows(out, "id")
        if [r["id"] for r in pred] != [r["id"] for r in sample]:
            raise RuntimeError("Incomplete reproduction output")
        stats[name] = compare_predictions(pred, reference)
    write_json(root/"repro_check.json", stats)
    print(stats)
    if any(v["share"] < .90 for v in stats.values()):
        print("Целевое совпадение не достигнуто; числовая метрика не изменена.")


if __name__ == "__main__":
    main()
