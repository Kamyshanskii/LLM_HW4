import argparse
from pathlib import Path
from common import prepare_subset, freeze_config, config

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train", default="data/train.jsonl")
    p.add_argument("--run", default="runs/main")
    p.add_argument("--n", type=int, default=500)
    a = p.parse_args()
    root = Path(a.run)
    freeze_config(root / "config.json", config())
    rows = prepare_subset(a.train, root / "subset.jsonl", a.n)
    print(f"Selected {len(rows)} tasks; budget {4*len(rows)} completions per method.")
if __name__ == "__main__":
    main()
