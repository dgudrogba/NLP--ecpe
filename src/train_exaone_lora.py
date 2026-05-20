import json
from pathlib import Path

import torch
from torch.utils.data import Dataset

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    TrainingArguments,
    Trainer,
)

from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
)


MODEL_NAME = "LGAI-EXAONE/EXAONE-4.0-32B"

TRAIN_PATH = Path("data/exaone_sft/train_sft.jsonl")
VALID_PATH = Path("data/exaone_sft/valid_sft.jsonl")

OUTPUT_DIR = Path("outputs/exaone_lora_adapter")

MAX_LENGTH = 1536


def read_jsonl(path):
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


class SFTDataset(Dataset):
    def __init__(self, records, tokenizer, max_length=1536):
        self.examples = []
        self.tokenizer = tokenizer
        self.max_length = max_length

        skipped = 0

        for rec in records:
            messages = rec["messages"]

            prompt_messages = messages[:-1]
            full_messages = messages

            prompt_text = tokenizer.apply_chat_template(
                prompt_messages,
                tokenize=False,
                add_generation_prompt=True
            )

            full_text = tokenizer.apply_chat_template(
                full_messages,
                tokenize=False,
                add_generation_prompt=False
            )

            prompt_ids = tokenizer(
                prompt_text,
                add_special_tokens=False
            )["input_ids"]

            full_ids = tokenizer(
                full_text,
                add_special_tokens=False
            )["input_ids"]

            if len(full_ids) > max_length:
                skipped += 1
                continue

            labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids):]

            if len(labels) != len(full_ids):
                skipped += 1
                continue

            self.examples.append({
                "input_ids": full_ids,
                "labels": labels,
                "attention_mask": [1] * len(full_ids)
            })

        print(f"[INFO] dataset examples: {len(self.examples)}")
        print(f"[INFO] skipped examples: {skipped}")

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        return self.examples[idx]


class DataCollatorForCausalLM:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.pad_token_id = tokenizer.pad_token_id

    def __call__(self, features):
        max_len = max(len(x["input_ids"]) for x in features)

        batch_input_ids = []
        batch_attention_mask = []
        batch_labels = []

        for x in features:
            input_ids = x["input_ids"]
            attention_mask = x["attention_mask"]
            labels = x["labels"]

            pad_len = max_len - len(input_ids)

            batch_input_ids.append(input_ids + [self.pad_token_id] * pad_len)
            batch_attention_mask.append(attention_mask + [0] * pad_len)
            batch_labels.append(labels + [-100] * pad_len)

        return {
            "input_ids": torch.tensor(batch_input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(batch_attention_mask, dtype=torch.long),
            "labels": torch.tensor(batch_labels, dtype=torch.long),
        }


def print_trainable_parameters(model):
    trainable = 0
    total = 0

    for _, param in model.named_parameters():
        total += param.numel()
        if param.requires_grad:
            trainable += param.numel()

    ratio = 100 * trainable / total
    print(f"[INFO] trainable params: {trainable:,}")
    print(f"[INFO] total params: {total:,}")
    print(f"[INFO] trainable ratio: {ratio:.4f}%")


def main():
    print("[INFO] tokenizer 로드")
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        trust_remote_code=True
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    tokenizer.padding_side = "right"

    print("[INFO] 4bit model 로드")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )

    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model)

    print("[INFO] LoRA 설정")
    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )

    model = get_peft_model(model, lora_config)
    print_trainable_parameters(model)

    print("[INFO] 데이터 로드")
    train_records = read_jsonl(TRAIN_PATH)
    valid_records = read_jsonl(VALID_PATH)

    train_dataset = SFTDataset(train_records, tokenizer, max_length=MAX_LENGTH)
    valid_dataset = SFTDataset(valid_records, tokenizer, max_length=MAX_LENGTH)

    collator = DataCollatorForCausalLM(tokenizer)

    print("[INFO] 학습 설정")
    args = TrainingArguments(
        output_dir=str(OUTPUT_DIR),
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=8,
        num_train_epochs=3,
        learning_rate=2e-4,
        warmup_ratio=0.03,
        logging_steps=10,
        save_strategy="epoch",
        eval_strategy="epoch",
        save_total_limit=2,
        bf16=True,
        optim="paged_adamw_8bit",
        report_to="none",
        remove_unused_columns=False,
        gradient_checkpointing=True,
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        eval_dataset=valid_dataset,
        data_collator=collator,
    )

    print("[INFO] 학습 시작")
    trainer.train()

    print("[INFO] LoRA adapter 저장")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)

    print("[DONE] 학습 완료")
    print(f"[DONE] adapter 저장 위치: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
