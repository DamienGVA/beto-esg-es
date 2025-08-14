import os
import argparse
import yaml
from dataclasses import dataclass
from typing import Optional
from datasets import load_dataset, DatasetDict
from transformers import (
    AutoTokenizer,
    AutoConfig,
    AutoModelForMaskedLM,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
    set_seed,
)
import torch

@dataclass
class Config:
    run_name: str
    seed: int
    data_dir: str
    train_file: str
    valid_file: str
    output_dir: str
    model_name_or_path: str
    tokenizer_name: str
    max_seq_length: int
    per_device_train_batch_size: int
    per_device_eval_batch_size: int
    gradient_accumulation_steps: int
    learning_rate: float
    weight_decay: float
    warmup_ratio: float
    num_train_steps: int
    save_steps: int
    eval_steps: int
    logging_steps: int
    fp16: bool = False
    bf16: bool = False
    resume_from_checkpoint: Optional[str] = None
    push_to_hub: bool = False

def load_config(path: str) -> Config:
    with open(path, "r") as f:
        y = yaml.safe_load(f)
    return Config(**y)

def get_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, required=True, help="Path to YAML config")
    return ap.parse_args()

def main():
    args = get_args()
    cfg = load_config(args.config)
    set_seed(cfg.seed)

    data_dir = cfg.data_dir
    train_path = os.path.join(data_dir, cfg.train_file)
    valid_path = os.path.join(data_dir, cfg.valid_file)

    # Load text files: each line is a document
    data_files = {"train": train_path}
    if os.path.exists(valid_path):
        data_files["validation"] = valid_path

    raw = load_dataset("text", data_files=data_files)

    tok = AutoTokenizer.from_pretrained(cfg.tokenizer_name, use_fast=True)

    def tokenize_fn(examples):
        return tok(
            examples["text"],
            truncation=True,
            padding=False,
            max_length=cfg.max_seq_length,
        )

    tokenized = raw.map(tokenize_fn, batched=True, remove_columns=["text"])

    model = AutoModelForMaskedLM.from_pretrained(cfg.model_name_or_path)
    data_collator = DataCollatorForLanguageModeling(tokenizer=tok, mlm=True, mlm_probability=0.15)

    os.makedirs(cfg.output_dir, exist_ok=True)

    args_tr = TrainingArguments(
        output_dir=cfg.output_dir,
        run_name=cfg.run_name,
        max_steps=cfg.num_train_steps,
        learning_rate=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
        warmup_ratio=cfg.warmup_ratio,
        per_device_train_batch_size=cfg.per_device_train_batch_size,
        per_device_eval_batch_size=cfg.per_device_eval_batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        evaluation_strategy="steps" if "validation" in tokenized else "no",
        save_steps=cfg.save_steps,
        eval_steps=cfg.eval_steps,
        logging_steps=cfg.logging_steps,
        logging_first_step=True,
        save_total_limit=5,
        fp16=cfg.fp16,
        bf16=cfg.bf16 and torch.cuda.is_available() and torch.cuda.get_device_properties(0).major >= 8,
        report_to=["none"],
        dataloader_num_workers=2,
    )

    trainer = Trainer(
        model=model,
        args=args_tr,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized.get("validation"),
        tokenizer=tok,
        data_collator=data_collator,
    )

    trainer.train(resume_from_checkpoint=cfg.resume_from_checkpoint)
    trainer.save_model(cfg.output_dir)
    tok.save_pretrained(cfg.output_dir)

    print("Training complete. Model saved to:", cfg.output_dir)

if __name__ == "__main__":
    main()