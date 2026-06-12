"""DPO fine-tuning of Mistral-7B-Instruct with a LoRA adapter."""

from typing import Dict

import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import DPOConfig, DPOTrainer

import config


def load_preference_dataset(repo_id: str):
    """Load the preference dataset pushed to the Hub in Part 1.

    Normalizes each row to ``{prompt, chosen, rejected}`` and returns the
    train split ready for ``DPOTrainer``.
    """
    ds = load_dataset(repo_id)

    def split_prompt_and_responses(sample) -> Dict[str, str]:
        return {
            "prompt": sample["prompt"],
            "chosen": sample["chosen"],
            "rejected": sample["rejected"],
        }

    return ds.map(split_prompt_and_responses)["train"]


def build_lora_model(base_model: str = config.BASE_MODEL):
    """Load the 4-bit base model and wrap it with a LoRA adapter."""
    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )

    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        trust_remote_code=True,
        quantization_config=quantization_config,
        device_map="auto",
    )

    tokenizer = AutoTokenizer.from_pretrained(base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    lora_config = LoraConfig(
        r=config.LORA_R,
        lora_alpha=config.LORA_ALPHA,
        target_modules=config.LORA_TARGET_MODULES,
        bias="none",
        lora_dropout=config.LORA_DROPOUT,
        task_type="CAUSAL_LM",
    )
    peft_model = get_peft_model(model, lora_config)
    return peft_model, tokenizer


def train_dpo(peft_model, tokenizer, train_dataset) -> DPOTrainer:
    """Run DPO training and return the fitted trainer."""
    dpo_config = DPOConfig(
        output_dir=config.DPO_OUTPUT_DIR,
        per_device_train_batch_size=config.DPO_BATCH_SIZE,
        gradient_accumulation_steps=config.DPO_GRAD_ACCUM,
        lr_scheduler_type="cosine",
        max_steps=config.DPO_MAX_STEPS,
        learning_rate=config.DPO_LEARNING_RATE,
        optim="paged_adamw_8bit",
        logging_steps=config.DPO_LOGGING_STEPS,
        max_length=config.DPO_MAX_LENGTH,
        max_target_length=config.DPO_MAX_TARGET_LENGTH,
        max_prompt_length=config.DPO_MAX_PROMPT_LENGTH,
    )

    trainer = DPOTrainer(
        peft_model,
        args=dpo_config,
        beta=config.DPO_BETA,
        train_dataset=train_dataset,
        tokenizer=tokenizer,
    )
    trainer.train()
    return trainer
