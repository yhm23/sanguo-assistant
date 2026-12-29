#!/usr/bin/env python3
"""三国演义助手 QLoRA 训练：Qwen3-4B-Instruct-2507 + Unsloth，8GB 显存配置。
用法：cd ~/sanguo && source unsloth_env/bin/activate && python3 train_qlora_20261229.py
"""
import json, os
os.environ.setdefault("HF_HUB_OFFLINE", "1")  # 模型在本地，不联网

from unsloth import FastLanguageModel
from unsloth.chat_templates import train_on_responses_only
from datasets import Dataset
from trl import SFTTrainer, SFTConfig

MODEL = os.path.expanduser("~/models/Qwen3-4B-Instruct-2507")
TRAIN_FILE = os.path.expanduser("~/sanguo/sft_train_20261229.jsonl")
VAL_FILE = os.path.expanduser("~/sanguo/sft_val_20261229.jsonl")
OUT = os.path.expanduser("~/sanguo/sanguo_lora_v1")
MAX_LEN = 2560

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=MODEL,
    max_seq_length=MAX_LEN,
    load_in_4bit=True,          # QLoRA：基座 4bit 量化，只训 LoRA
    dtype=None,                  # 自动 bf16
)
model = FastLanguageModel.get_peft_model(
    model,
    r=16, lora_alpha=32, lora_dropout=0,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"],
    use_gradient_checkpointing="unsloth",
    random_state=20261229,
)

def load(path):
    rows = [json.loads(x) for x in open(path, encoding="utf-8") if x.strip()]
    texts = [tokenizer.apply_chat_template(r["messages"], tokenize=False) for r in rows]
    return Dataset.from_dict({"text": texts})

train_ds, val_ds = load(TRAIN_FILE), load(VAL_FILE)
print(f"训练 {len(train_ds)} 条，验证 {len(val_ds)} 条")

trainer = SFTTrainer(
    model=model, tokenizer=tokenizer,
    train_dataset=train_ds, eval_dataset=val_ds,
    args=SFTConfig(
        dataset_text_field="text",
        max_length=MAX_LEN,
        per_device_train_batch_size=1,       # 8GB 显存：batch 1
        gradient_accumulation_steps=8,       # 等效 batch 8
        num_train_epochs=3,
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        logging_steps=10,
        eval_strategy="epoch",
        save_strategy="epoch",
        output_dir=OUT + "_ckpt",
        optim="adamw_8bit",
        bf16=True,
        report_to=[],
        seed=20261229,
    ),
)
# 只对 assistant 回答算 loss，system/user 不训（completion-only）
trainer = train_on_responses_only(
    trainer,
    instruction_part="<|im_start|>user\n",
    response_part="<|im_start|>assistant\n",
)

stats = trainer.train()
print("训练完成：", stats.metrics)
model.save_pretrained(OUT)
tokenizer.save_pretrained(OUT)
print("LoRA adapter 已保存到", OUT)
