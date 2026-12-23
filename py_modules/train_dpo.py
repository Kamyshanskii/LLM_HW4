"""DPO from fresh base model; same saved preference pairs for both beta values."""
import argparse
import time
from pathlib import Path
from common import *

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="runs/main")
    p.add_argument("--beta", type=float, choices=[0.1,0.3], default=0.1)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    root = Path(a.run)
    if a.smoke and root.name == "main":
        raise RuntimeError("Smoke must use isolated directory")
    name = "dpo" if a.beta == 0.1 else "dpo_beta03"
    out = root/name
    if (out/"summary.json").exists():
        print("Already completed:", out); return
    pairs = read_rows(root/"pairs.jsonl","id")
    if a.smoke:
        pairs = pairs[:4]
    if not pairs:
        raise RuntimeError("No preference pairs")
    freeze_config(out/"run_config.json",dict(precision="fp16", initial_loss_scale=1.0, beta=a.beta, pairs_sha256=digest(root/"pairs.jsonl"),
                  seed=SEED, smoke=a.smoke, lora=dict(rank=16, alpha=32, dropout=0.0),
                  learning_rate=5e-5, epochs=1, batch=1, gradient_accumulation=4,
                  model=MODEL, revision=REVISION))
    import torch
    from datasets import Dataset
    from trl import DPOTrainer, DPOConfig
    from transformers.trainer_utils import get_last_checkpoint
    from transformers import TrainerCallback
    seed_everything()
    tok, model = tokenizer(), load_model(training=True)
    records = []
    tokenized = []
    max_len = 0
    for r in pairs:
        prompt = render(tok,r["question"])
        # Strings are already rendered; TRL must not apply a second chat template.
        row = dict(prompt=prompt, chosen=r["chosen"], rejected=r["rejected"])
        p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        actual = dict(prompt_ids=p_ids)
        for key in ("chosen","rejected"):
            ids = r[key+"_ids"]
            if not 0 < len(ids) <= MAX_NEW:
                raise RuntimeError(f"Unexpected sampled completion length: {r['id']}")
            if tok.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False) != row[key]:
                raise RuntimeError("Stored sampled IDs do not decode to stored text")
            actual[key+"_ids"] = ids
            max_len = max(max_len,len(p_ids)+len(ids))
        records.append(row)
        tokenized.append(actual)
    max_len = max(512, max_len)
    write_json(out/"environment.json", environment())
    args = DPOConfig(output_dir=str(out/"checkpoints"), beta=a.beta, learning_rate=5e-5,
          num_train_epochs=1, per_device_train_batch_size=1, gradient_accumulation_steps=4,
          fp16=True, bf16=False, gradient_checkpointing=True,
          gradient_checkpointing_kwargs={"use_reentrant":False},
          max_length=max_len, logging_steps=1, save_strategy="steps", save_steps=10,
          save_total_limit=2, seed=SEED, data_seed=SEED, report_to="none",
          remove_unused_columns=False, optim="adamw_torch", dataloader_num_workers=0,
          precompute_ref_log_probs=False, disable_dropout=True,
          max_steps=1 if a.smoke else -1)
    stats_path=out/"session_stats.json"
    previous=read_json(stats_path) if stats_path.exists() else dict(seconds=0,peak_memory_gb=0)
    started=time.monotonic()
    class TimingCallback(TrainerCallback):
        def on_save(self,args,state,control,**kwargs):
            write_json(stats_path,dict(seconds=previous["seconds"]+time.monotonic()-started,
                         peak_memory_gb=max(previous["peak_memory_gb"],torch.cuda.max_memory_allocated()/2**30)))
    trainer = DPOTrainer(model=model, ref_model=None, args=args,
                         train_dataset=Dataset.from_list(records), processing_class=tok,
                         peft_config=lora_config(0.0),callbacks=[TimingCallback()])
    configure_training_amp(trainer, initial_scale=1.0)
    trainable = [n for n,p in trainer.model.named_parameters() if p.requires_grad]
    if not trainable or any("lora_" not in n for n in trainable):
        raise RuntimeError("Non-LoRA parameters are trainable or no adapter")
    # Use exact sampled token IDs, rather than retokenizing the completion text
    # across a BPE boundary. TRL still owns collator, forward, reference and loss.
    cols=set(trainer.train_dataset.column_names)
    if {"prompt_ids","chosen_ids","rejected_ids"} <= cols:
        trainer.train_dataset=Dataset.from_list(tokenized)
    elif {"prompt_input_ids","chosen_input_ids","rejected_input_ids"} <= cols:
        trainer.train_dataset=Dataset.from_list([
            {k.replace("_ids","_input_ids"):v for k,v in r.items()} for r in tokenized])
    else:
        raise RuntimeError(f"Unknown TRL DPO token schema: {cols}")
    sample=trainer.train_dataset[0]
    collated=trainer.data_collator([sample])
    write_json(out/"tokenization_check.json", {k: list(v.shape) for k,v in collated.items() if hasattr(v,"shape")})
    if "completion_mask" in collated:
        assert int(collated["completion_mask"].sum()) == len(tokenized[0]["chosen_ids"])+len(tokenized[0]["rejected_ids"])
    torch.cuda.reset_peak_memory_stats()
    checkpoint_dir = out/"checkpoints"
    resume = get_last_checkpoint(str(checkpoint_dir)) if checkpoint_dir.exists() else None
    t = time.monotonic()
    trainer.train(resume_from_checkpoint=resume)
    trainer.save_model(str(out/"adapter"))
    tok.save_pretrained(out/"adapter")
    trainer.save_state()
    write_json(out/"training_log.json",trainer.state.log_history)
    elapsed=previous["seconds"]+time.monotonic()-started
    peak=max(previous["peak_memory_gb"],torch.cuda.max_memory_allocated()/2**30)
    write_json(stats_path,dict(seconds=elapsed,peak_memory_gb=peak))
    write_json(out/"summary.json",dict(name=name,method="DPO",beta=a.beta,pairs=len(pairs),
                generations=read_json(root/"pair_stats.json")["generations"],
                new_generations=0, train_minutes=elapsed/60,
                peak_memory_gb=peak,
                resumed=bool(resume), trainable_parameters=sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)))
if __name__ == "__main__":
    main()
