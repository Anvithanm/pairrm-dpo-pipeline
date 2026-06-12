"""Part 2a — DPO fine-tune Mistral-7B-Instruct and push the PEFT adapter.

Steps:
  1. Load the preference dataset from the Hub (created in Part 1).
  2. Wrap the 4-bit base model with a LoRA adapter.
  3. Train with DPO.
  4. Save the adapter locally and push it to the Hub.

Run from the project root:
    python scripts/part2_train_dpo.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from pairrm_dpo import dpo
from pairrm_dpo.auth import hf_login


def main() -> None:
    token = hf_login()

    # 1) Load the Part 1 preference dataset.
    dataset_repo = config.repo_id(config.PREFERENCE_DATASET_NAME)
    print(f"Loading preference dataset from {dataset_repo} ...")
    train_dataset = dpo.load_preference_dataset(dataset_repo)
    print(train_dataset)

    # 2) Build the LoRA-wrapped base model.
    print("Loading base model (4-bit) and attaching LoRA adapter...")
    peft_model, tokenizer = dpo.build_lora_model()

    # 3) Train with DPO.
    print("Starting DPO training...")
    trainer = dpo.train_dpo(peft_model, tokenizer, train_dataset)

    # 4) Save locally and push the PEFT adapter to the Hub.
    print(f"Saving adapter locally to ./{config.LOCAL_ADAPTER_DIR} ...")
    trainer.model.save_pretrained(config.LOCAL_ADAPTER_DIR)
    tokenizer.save_pretrained(config.LOCAL_ADAPTER_DIR)

    adapter_repo = config.repo_id(config.DPO_ADAPTER_NAME)
    print(f"Pushing PEFT adapter to {adapter_repo} ...")
    trainer.model.push_to_hub(adapter_repo, token=token)
    print("Done. Adapter pushed:")
    print(f"  https://huggingface.co/{adapter_repo}")


if __name__ == "__main__":
    main()
