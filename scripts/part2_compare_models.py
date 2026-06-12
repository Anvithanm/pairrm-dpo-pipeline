"""Part 2b — Compare original vs DPO-fine-tuned completions on held-out data.

Steps:
  1. Sample 10 instructions from the Lima TEST split (unseen during training).
  2. Generate one completion each from the original and the DPO models.
  3. Build a pandas DataFrame (instruction, original, DPO) and print it to stdout.

Run from the project root:
    python scripts/part2_compare_models.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from pairrm_dpo import comparison, data, generation
from pairrm_dpo.auth import hf_login


def main() -> None:
    hf_login()

    # 1) Sample 10 unseen (test-split) instructions.
    print("Sampling 10 held-out instructions from the Lima test split...")
    lima_ds = data.load_lima()
    sample_instructions = data.sample_eval_instructions(lima_ds)

    # 2a) Original model completions.
    print("Loading original Mistral-7B-Instruct (4-bit) and generating...")
    og_model, og_tokenizer = generation.load_model_and_tokenizer(config.BASE_MODEL)
    original = generation.generate_responses(og_model, og_tokenizer, sample_instructions)

    # 2b) DPO fine-tuned model completions.
    dpo_repo = config.repo_id(config.DPO_ADAPTER_NAME)
    print(f"Loading DPO fine-tuned model {dpo_repo} (4-bit) and generating...")
    dpo_model, dpo_tokenizer = generation.load_model_and_tokenizer(dpo_repo)
    dpo_responses = generation.generate_responses(dpo_model, dpo_tokenizer, sample_instructions)

    # 3) Build and print the comparison DataFrame.
    rows = comparison.build_comparison(original, dpo_responses)
    df = comparison.to_dataframe(rows)
    print("\nInstruction | original model completion | DPO fine-tuned completion\n")
    print(df.to_string())


if __name__ == "__main__":
    main()
