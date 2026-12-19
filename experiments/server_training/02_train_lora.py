#!/usr/bin/env python3
"""Safe single-GPU A100 BF16 LoRA SFT with disk/VRAM guardrails and strict no-truncation filtering."""
import argparse
import json
import os
from pathlib import Path
import shutil
import time

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments


def check_disk_guard(min_free_gb: int = 220):
    free_gb = shutil.disk_usage("/").free / (1024 ** 3)
    print(f"[disk_guard] / free = {free_gb:.1f} GB (min required = {min_free_gb} GB)", flush=True)
    if free_gb < min_free_gb:
        raise RuntimeError(f"Root disk free space {free_gb:.1f} GB < {min_free_gb} GB safety threshold!")


def build_examples(data_path: Path, tokenizer, max_seq_len: int):
    rows = [json.loads(l) for l in data_path.read_text().split("\n") if l.strip()]
    examples = []
    skipped_too_long = 0
    for r in rows:
        prompt_msgs = [{"role": "user", "content": r["prompt"]}]
        prompt_str = tokenizer.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)
        target_str = f"<think>\n{r['reasoning'].strip()}\n</think>\n\n{r['answer'].strip()}{tokenizer.eos_token}"
        p_ids = tokenizer(prompt_str, add_special_tokens=False)["input_ids"]
        t_ids = tokenizer(target_str, add_special_tokens=False)["input_ids"]
        if len(p_ids) + len(t_ids) > max_seq_len:
            skipped_too_long += 1
            continue
        input_ids = p_ids + t_ids
        labels = [-100] * len(p_ids) + t_ids
        examples.append({"input_ids": input_ids, "attention_mask": [1] * len(input_ids), "labels": labels})
    print(f"[data] loaded={len(rows)} kept={len(examples)} skipped_gt_{max_seq_len}={skipped_too_long}", flush=True)
    return examples, skipped_too_long


def collate_fn(batch):
    # micro_batch_size=1 so no padding needed; handles batch>1 safely if ever changed
    max_len = max(len(x["input_ids"]) for x in batch)
    input_ids, attention_mask, labels = [], [], []
    for x in batch:
        pad = max_len - len(x["input_ids"])
        input_ids.append(x["input_ids"] + [0] * pad)
        attention_mask.append(x["attention_mask"] + [0] * pad)
        labels.append(x["labels"] + [-100] * pad)
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=str(Path.home() / "tmp_cache/models/Qwen3.5-9B"))
    ap.add_argument("--data", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--max-seq-len", type=int, default=8192)
    ap.add_argument("--grad-accum", type=int, default=32)
    ap.add_argument("--seed", type=int, default=20261218)
    ap.add_argument("--wandb-project", default="cot-analyse")
    ap.add_argument("--wandb-entity", default="zrpchuang-south-china-university-of-technology")
    ap.add_argument("--wandb-run-name", default="")
    ap.add_argument("--wandb-key-file", default=str(Path.home() / ".config/cot_gen/wandb.key"))
    args = ap.parse_args()

    check_disk_guard(220)
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    report_to = "none"
    wk_path = Path(args.wandb_key_file)
    if args.wandb_project and (os.environ.get("WANDB_API_KEY") or wk_path.exists()):
        if not os.environ.get("WANDB_API_KEY") and wk_path.exists():
            os.environ["WANDB_API_KEY"] = wk_path.read_text().strip()
        os.environ["WANDB_PROJECT"] = args.wandb_project
        if args.wandb_entity:
            os.environ["WANDB_ENTITY"] = args.wandb_entity
        if not os.environ.get("WANDB_MODE"):
            try:
                import urllib.request
                with urllib.request.urlopen("https://api.wandb.ai/graphql", timeout=5) as _:
                    pass
            except Exception as e:
                if "403" in str(e) or "timed out" in str(e).lower():
                    os.environ["WANDB_MODE"] = "offline"
                    print(f"[wandb] api.wandb.ai unreachable ({e}); switching to WANDB_MODE=offline", flush=True)
        report_to = "wandb"
        print(f"[wandb] enabled mode={os.environ.get('WANDB_MODE', 'online')} project={args.wandb_project} entity={args.wandb_entity} run={args.wandb_run_name}", flush=True)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    lora_dir = out_dir / "lora"

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    examples, skipped = build_examples(Path(args.data), tokenizer, args.max_seq_len)
    if len(examples) < 10:
        raise RuntimeError(f"Too few training examples: {len(examples)}")
    ds = Dataset.from_list(examples)

    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map={"": 0},
        trust_remote_code=True,
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable()

    lora_cfg = LoraConfig(
        r=args.rank,
        lora_alpha=args.alpha,
        lora_dropout=0.05,
        target_modules="all-linear",
        task_type="CAUSAL_LM",
        bias="none",
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    train_args = TrainingArguments(
        output_dir=str(out_dir / "_tmp_ckpt"),
        per_device_train_batch_size=1,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        num_train_epochs=args.epochs,
        lr_scheduler_type="cosine",
        warmup_steps=max(1, int(len(ds) // args.grad_accum * args.epochs * 0.05)),
        weight_decay=0.01,
        max_grad_norm=1.0,
        bf16=True,
        logging_steps=5,
        save_strategy="no",
        report_to=report_to,
        run_name=args.wandb_run_name or None,
        seed=args.seed,
        dataloader_num_workers=2,
        remove_unused_columns=False,
    )

    trainer = Trainer(model=model, args=train_args, train_dataset=ds, data_collator=collate_fn)
    train_out = trainer.train()
    model.save_pretrained(str(lora_dir))
    tokenizer.save_pretrained(str(lora_dir))
    shutil.rmtree(out_dir / "_tmp_ckpt", ignore_errors=True)

    peak_gib = torch.cuda.max_memory_allocated() / (1024 ** 3)
    meta = {
        "model_dir": args.model_dir,
        "data": args.data,
        "kept_examples": len(examples),
        "skipped_gt_max_len": skipped,
        "lr": args.lr,
        "epochs": args.epochs,
        "rank": args.rank,
        "alpha": args.alpha,
        "global_batch": args.grad_accum,
        "train_loss": float(train_out.training_loss),
        "steps": int(train_out.global_step),
        "runtime_s": round(time.time() - t0, 1),
        "peak_vram_gib": round(peak_gib, 2),
        "lora_dir": str(lora_dir),
    }
    (out_dir / "train_summary.json").write_text(json.dumps(meta, indent=2) + "\n")
    print("=== TRAIN_DONE ===", json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
