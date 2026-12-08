#!/usr/bin/env python3
"""LoRA fine-tune of openbmb/MiniCPM5-1B on train/data/sft.jsonl (laptop RTX 5060, 8 GB).

Loss only on completion tokens (the tool call or the answer). Text is tokenized with
add_special_tokens=False: the rendered prompt already starts with <s>, and that matches llama.cpp
token for token (checked on 20 samples).
  train/.venv/bin/python train/train.py [--epochs 2] [--max-steps N]
Then: python3 ~/.local/src/llama.cpp/convert_lora_to_gguf.py --base <hf snapshot> train/out/lora \
        --outtype f16 --outfile train/out/minicpm-stack-lora.gguf
"""
import argparse, json, os, random

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainerCallback, TrainingArguments

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = "openbmb/MiniCPM5-1B"


class Data(torch.utils.data.Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return self.rows[i]


def encode(tok, rows, max_len):
    out = []
    for r in rows:
        p = tok(r["prompt"], add_special_tokens=False)["input_ids"]
        c = tok(r["completion"], add_special_tokens=False)["input_ids"]
        if len(p) + len(c) <= max_len:
            out.append({"input_ids": p + c, "n_completion": len(c)})
    return out


def collate(batch):  # batch size 1: no padding needed
    b = batch[0]
    return {"input_ids": torch.tensor([b["input_ids"]]), "n_completion": b["n_completion"]}


class CompletionTrainer(Trainer):
    """Loss on the completion only, and logits only for those positions: the completion is always at the end,
    so logits_to_keep avoids a [seq x 130k vocab] tensor for the ~2.4k-token tool-schema prompt (OOM on 8 GB)."""

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        ids, n = inputs["input_ids"], inputs["n_completion"]
        logits = model(input_ids=ids, logits_to_keep=n + 1).logits[:, :-1].float()
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), ids[:, -n:].reshape(-1))
        return (loss, None) if return_outputs else loss


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=4096)
    ap.add_argument("--data", default=os.path.join(HERE, "data", "sft.jsonl"))
    ap.add_argument("--out", default=os.path.join(HERE, "out", "lora"))
    ap.add_argument("--metrics", default=os.path.join(HERE, "out", "metrics.jsonl"))
    ap.add_argument("--val-every", type=int, default=25, help="steps between validation-loss measurements")
    ap.add_argument("--ckpt", action="store_true", help="gradient checkpointing: needed if llama-server shares the GPU")
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(BASE)
    rows = [json.loads(l) for l in open(a.data)]
    random.Random(0).shuffle(rows)
    data = encode(tok, rows, a.max_len)
    n_val = max(20, len(data) // 30)
    train, val = data[n_val:], data[:n_val]
    toks = sum(len(d["input_ids"]) for d in train)
    print(f"{len(train)} train / {len(val)} val samples ({len(rows) - len(data)} over {a.max_len} tokens dropped), "
          f"{toks / 1e6:.1f}M tokens per epoch")

    model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.bfloat16, attn_implementation="sdpa").cuda()
    if a.ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.05,
                                             target_modules="all-linear", task_type="CAUSAL_LM"))
    model.print_trainable_parameters()

    def val_loss():
        model.eval()
        with torch.no_grad():
            tot = sum(trainer.compute_loss(model, {k: v.cuda() if torch.is_tensor(v) else v for k, v in collate([d]).items()}).item()
                      for d in val)
        model.train()
        return tot / len(val)

    args = TrainingArguments(
        output_dir=os.path.join(HERE, "out", "ckpt"), num_train_epochs=a.epochs, max_steps=a.max_steps,
        per_device_train_batch_size=1, gradient_accumulation_steps=16, learning_rate=a.lr, lr_scheduler_type="cosine",
        warmup_ratio=0.03, bf16=True, logging_steps=1, eval_strategy="no",
        save_strategy="no", report_to=[], dataloader_num_workers=0, remove_unused_columns=False)
    metrics = open(a.metrics, "w")

    def record(**row):  # one JSON line per event, for graphing loss/convergence later
        metrics.write(json.dumps(row) + "\n")
        metrics.flush()

    class Metrics(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kw):
            record(**{"step": state.global_step, "epoch": state.epoch} | {k: float(v) for k, v in (logs or {}).items()})

        def on_step_end(self, args, state, control, **kw):
            if state.global_step % a.val_every == 0:
                v = val_loss()
                record(step=state.global_step, epoch=state.epoch, val_loss=v)
                print(f"step {state.global_step}: val loss {v:.4f}", flush=True)

    trainer = CompletionTrainer(model=model, args=args, train_dataset=Data(train), data_collator=collate, callbacks=[Metrics()])
    v = val_loss()
    record(step=0, epoch=0.0, val_loss=v, run=vars(a), n_train=len(train), n_val=len(val))
    print(f"val loss before: {v:.4f}")
    trainer.train()
    v = val_loss()
    record(step=trainer.state.global_step, epoch=trainer.state.epoch, val_loss=v)
    print(f"val loss after: {v:.4f}")
    model.save_pretrained(a.out)
    print("saved", a.out)
