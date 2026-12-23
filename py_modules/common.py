"""Shared configuration, strict JSONL IO, model loading and generation."""
import hashlib
import json
import os
import random
import re
from pathlib import Path
from score import extract_answer, is_correct, to_number

MODEL = "Qwen/Qwen3.5-0.8B"
# Pin the official model revision for identical tokenizer, weights and template.
REVISION = "f35bff78516d5b109092c941393bb6b124723ab1"
SEED = 42
MAX_NEW = 256
SAMPLES = 4
PROMPT = ("Solve the following math word problem step by step. Use short, clear calculations. "
          "Keep your solution concise. End with exactly one final line in the format #### <number>. "
          "Write only the number after ####, without units or extra text.\n\nProblem:\n")
SAMPLE_KW = dict(do_sample=True, temperature=0.7, top_p=0.95, top_k=0, repetition_penalty=1.0)
GREEDY_KW = dict(do_sample=False, temperature=1.0, top_p=1.0, top_k=0, repetition_penalty=1.0)
LAST = re.compile(r"(?m)^####[ \t]+-?(?:\d+(?:\.\d+)?|\d{1,3}(?:,\d{3})+(?:\.\d+)?|\.\d+)[ \t]*\Z")

def format_ok(text):
    return int(text.count("####") == 1 and LAST.search(text.rstrip()) is not None
               and to_number(extract_answer(text)) is not None)

def reward_parts(text, answer):
    return int(is_correct(text, answer)), format_ok(text)

def read_rows(path, unique=None):
    rows = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("not a JSON object")
                rows.append(row)
            except Exception as e:
                raise ValueError(f"{path}:{i}: {e}") from e
    if unique is not None:
        keys = [r[unique] for r in rows]
        if len(set(keys)) != len(keys):
            raise ValueError(f"duplicate {unique} in {path}")
    return rows

def write_rows(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)

def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)

def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def freeze_config(path, data):
    if Path(path).exists():
        if read_json(path) != data:
            raise RuntimeError(f"Configuration changed: {path}. Use a fresh run directory.")
    else:
        write_json(path, data)

def config():
    return dict(model=MODEL, revision=REVISION, seed=SEED, max_new_tokens=MAX_NEW,
                samples=SAMPLES, prompt=PROMPT, enable_thinking=False, sample=SAMPLE_KW,
                greedy=GREEDY_KW, dtype="float32", inference_amp="float16")

def prepare_subset(train, output, n=500):
    if not 4 <= n <= 1000 or n % 2:
        raise ValueError("Choose an even number of tasks (4..1000).")
    rows = read_rows(train, "id")
    selected = random.Random(SEED).sample(rows, n)
    selected = [{k: r[k] for k in ("id", "question", "answer")} for r in selected]
    if Path(output).exists():
        if read_rows(output, "id") != selected:
            raise RuntimeError("Subset differs from saved subset")
    else:
        write_rows(output, selected)
    return selected

def tokenizer():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    return tok

def render(tok, question):
    result = tok.apply_chat_template([{"role": "user", "content": PROMPT + question}],
                                     tokenize=False, add_generation_prompt=True,
                                     enable_thinking=False)
    if not isinstance(result, str) or not re.search(r"<think>\s*</think>\s*$", result):
        raise RuntimeError("Unexpected Qwen chat template: non-thinking prefix not confirmed")
    return result

def load_model(adapter="none", training=False):
    import torch
    from transformers import AutoModelForCausalLM
    if not torch.cuda.is_available():
        raise RuntimeError("GPU required. Use Colab T4.")
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION,
                                                dtype=torch.float32, attn_implementation="sdpa")
    model.to("cuda")
    if adapter != "none":
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter, is_trainable=training)
    model.config.use_cache = not training
    model.train(training)
    return model

def lora_config(dropout=0.05):
    from peft import LoraConfig
    return LoraConfig(r=16, lora_alpha=32, target_modules="all-linear",
                      lora_dropout=dropout, bias="none", task_type="CAUSAL_LM")

def seed_everything(seed=SEED):
    import torch
    from transformers import set_seed
    set_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = False

def generate(model, tok, questions, sample=False, k=1):
    import torch
    prompts = [render(tok, q) for q in questions]
    batch = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
    from transformers import GenerationConfig
    eos = model.generation_config.eos_token_id or tok.eos_token_id
    eos_ids = {eos} if isinstance(eos, int) else set(eos)
    generation = GenerationConfig(**(SAMPLE_KW if sample else GREEDY_KW),
                                  max_new_tokens=MAX_NEW, num_return_sequences=k,
                                  eos_token_id=eos, pad_token_id=tok.pad_token_id,
                                  use_cache=True, num_beams=1)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        out = model.generate(**batch, generation_config=generation)
    out = out[:, batch["input_ids"].shape[1]:].tolist()
    results = []
    for ids in out:
        end = next((i + 1 for i, token in enumerate(ids) if token in eos_ids), len(ids))
        ids = ids[:end]
        text = tok.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        results.append(dict(text=text, answer=extract_answer(text), tokens=len(ids),
                            truncated=len(ids) == MAX_NEW and ids[-1] not in eos_ids,
                            token_ids=ids))
    assert len(results) == len(questions) * k
    return results

def environment():
    import importlib.metadata as md
    import platform
    import torch
    return dict(python=platform.python_version(), torch=torch.__version__, cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                packages={p: md.version(p) for p in ("transformers","trl","peft","accelerate","datasets","bitsandbytes","fla-core","matplotlib")})

# T4: the default AMP scale produced NaN gradients in the Colab smoke run.
FP16_INITIAL_SCALE = 128.0

def configure_training_amp(trainer, initial_scale=FP16_INITIAL_SCALE):
    """Use a conservative initial AMP scale; checkpoints restore their scaler state."""
    import math
    from transformers import TrainerCallback
    scaler = trainer.accelerator.scaler
    if scaler is None:
        raise RuntimeError("FP16 GradScaler unavailable")
    state = scaler.state_dict()
    if "scale" not in state:
        raise RuntimeError("Unexpected GradScaler state")
    state["scale"] = initial_scale
    scaler.load_state_dict(state)
    print("Initial loss scale:", scaler.get_scale(), flush=True)

    class NumericalSafety(TrainerCallback):
        def on_step_end(self, args, state, control, **kwargs):
            if trainer.accelerator.optimizer_step_was_skipped:
                raise RuntimeError(
                    f"Optimizer step {state.global_step} skipped (AMP overflow). "
                    "Do not use this run as a completed experiment."
                )
        def on_log(self, args, state, control, logs=None, **kwargs):
            for key in ("loss", "grad_norm"):
                if logs is not None and key in logs and not math.isfinite(float(logs[key])):
                    raise RuntimeError(f"Nonfinite {key} at optimizer step {state.global_step}: {logs[key]}")
    trainer.add_callback(NumericalSafety())
