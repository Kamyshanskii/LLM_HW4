"""GRPO with auditable exact rollouts and no DPO initialization."""
import argparse
import time
from pathlib import Path
from common import *
from reward import RewardAudit

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="runs/main")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--stop-after", type=int, help="Graceful stop at absolute optimizer step, then resume without this flag")
    a = p.parse_args()
    root=Path(a.run)
    if a.smoke and root.name=="main":
        raise RuntimeError("Use isolated smoke directory")
    out=root/"grpo"
    if (out/"summary.json").exists():
        print("Already completed:",out); return
    tasks=read_rows(root/"subset.jsonl","id")
    if a.smoke:
        tasks=tasks[:2]
    n=len(tasks)
    if n%2 or n<2:
        raise RuntimeError("Even number of questions required")
    steps=n//2
    freeze_config(out/"run_config.json",dict(precision="fp16", initial_loss_scale=FP16_INITIAL_SCALE, subset=digest(root/"subset.jsonl"), smoke=a.smoke,
                  model=MODEL, revision=REVISION, beta=0.04, learning_rate=1e-5,
                  num_generations=4, generation_batch_size=8, per_device_train_batch_size=4,
                  gradient_accumulation_steps=2, num_iterations=1, steps=steps,
                  lora=dict(rank=16, alpha=32, dropout=0.0), seed=SEED))
    import torch
    from datasets import Dataset
    from trl import GRPOTrainer, GRPOConfig
    from transformers import TrainerCallback
    from transformers.trainer_utils import get_last_checkpoint
    seed_everything()
    tok, model=tokenizer(),load_model(training=True)
    data=Dataset.from_list([dict(prompt=render(tok,t["question"]),ground_truth=str(t["answer"]),
                            task_id=t["id"]) for t in tasks])
    audit=RewardAudit(out/"rollouts.jsonl",[t["id"] for t in tasks])
    checkpoints=out/"checkpoints"
    resume=get_last_checkpoint(str(checkpoints)) if checkpoints.exists() else None
    completed=0
    if resume:
        completed=read_json(Path(resume)/"trainer_state.json")["global_step"]
    pending=out/"pending_step.json"
    if pending.exists() or len(audit.rows)!=8*completed:
        raise RuntimeError("Interrupted mid-rollout or uncommitted checkpoint. Refusing silent regeneration. "
                           "Keep the logs; see README recovery.")
    if a.stop_after is not None and not completed<a.stop_after<steps:
        raise ValueError("--stop-after must be greater than checkpoint and less than total steps")
    stats_path=out/"session_stats.json"
    prev=read_json(stats_path) if stats_path.exists() else dict(seconds=0,peak_memory_gb=0)
    start=time.monotonic()

    class BudgetCallback(TrainerCallback):
        def on_step_begin(self,args,state,control,**kwargs):
            if pending.exists() or len(audit.rows)!=8*state.global_step:
                raise RuntimeError("Rollout ledger does not match optimizer step")
            write_json(pending,dict(step=state.global_step+1,generations_before=len(audit.rows)))
        def on_step_end(self,args,state,control,**kwargs):
            if len(audit.rows)!=8*state.global_step:
                raise RuntimeError("Actual generation count differs from expected; check TRL mechanism")
            control.should_save=True
            if a.stop_after==state.global_step:
                control.should_training_stop=True
            return control
        def on_save(self,args,state,control,**kwargs):
            cp=checkpoints/f"checkpoint-{state.global_step}"
            if not (cp/"trainer_state.json").exists():
                raise RuntimeError("Missing trainer state on save")
            write_json(stats_path,dict(seconds=prev["seconds"]+time.monotonic()-start,
                     peak_memory_gb=max(prev["peak_memory_gb"],torch.cuda.max_memory_allocated()/2**30)))
            if pending.exists():
                pending.unlink()
            return control

    args=GRPOConfig(output_dir=str(checkpoints), learning_rate=1e-5, beta=0.04,
         num_train_epochs=1, max_steps=steps, num_generations=4,
         generation_batch_size=8, per_device_train_batch_size=4, gradient_accumulation_steps=2,
         num_iterations=1, max_completion_length=MAX_NEW, temperature=0.7, top_p=0.95,
         top_k=0, repetition_penalty=1.0, use_vllm=False,
         fp16=True,bf16=False, gradient_checkpointing=True,
         gradient_checkpointing_kwargs={"use_reentrant":False}, remove_unused_columns=False,
         shuffle_dataset=False, logging_steps=1, save_strategy="steps", save_steps=1,
         save_total_limit=2, seed=SEED, data_seed=SEED, report_to="none",
         optim="adamw_torch", dataloader_num_workers=0, disable_dropout=True)
    # Bound method is wrapped because TRL expects reward function __name__.
    def verified_reward(completions,ground_truth,task_id,completion_ids,**kwargs):
        return audit.score(completions,ground_truth,task_id,completion_ids,**kwargs)
    trainer=GRPOTrainer(model=model,args=args,reward_funcs=verified_reward,
                         train_dataset=data,processing_class=tok,peft_config=lora_config(0.0),
                         callbacks=[BudgetCallback()])
    configure_training_amp(trainer)
    trainable=[n for n,p in trainer.model.named_parameters() if p.requires_grad]
    if not trainable or any("lora_" not in n for n in trainable):
        raise RuntimeError("Non-LoRA parameters trainable or no adapter")
    write_json(out/"environment.json",environment())
    torch.cuda.reset_peak_memory_stats()
    trainer.train(resume_from_checkpoint=resume)
    write_json(out/"training_log.json",trainer.state.log_history)
    if trainer.state.global_step < steps:
        print("Gracefully stopped, resume using identical command without --stop-after.")
        return
    audit.verify_complete()
    trainer.save_model(str(out/"adapter"))
    tok.save_pretrained(out/"adapter")
    trainer.save_state()
    stats=read_json(stats_path)
    write_json(out/"summary.json",dict(name="grpo",method="GRPO",generations=len(audit.rows),
               new_generations=len(audit.rows), beta=0.04,train_minutes=stats["seconds"]/60,
               peak_memory_gb=stats["peak_memory_gb"], optimizer_steps=steps,
               trainable_parameters=sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)))
if __name__=="__main__":
    main()
