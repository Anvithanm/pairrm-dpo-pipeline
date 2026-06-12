"""Part 1 — Generate a preference dataset with PairRM and push it to the Hub.

Steps:
  1. Extract instructions from the Lima dataset (train split).
  2. Sample 50 instructions.
  3. Generate 5 responses per instruction with Mistral-7B-Instruct.
  4. Rank responses with PairRM -> chosen (rank 1) / rejected (rank 5).
  5. Push the preference dataset to the Hugging Face Hub.

Run from the project root:
    python scripts/part1_build_preference_dataset.py
"""

import os
import pickle
import sys

# Make the project root importable when run directly.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from pairrm_dpo import data, generation, preference
from pairrm_dpo.auth import hf_login


def main() -> None:
    hf_login()
    os.makedirs(config.ARTIFACT_DIR, exist_ok=True)

    # 1-2) Load Lima and sample 50 train instructions.
    print("Loading Lima dataset and sampling instructions...")
    lima_ds = data.load_lima()
    sample_instructions = data.sample_train_instructions(lima_ds)
    print(f"Sampled {len(sample_instructions)} instructions.")

    # 3) Generate 5 responses per instruction.
    print("Loading Mistral-7B-Instruct (8-bit) and generating responses...")
    model, tokenizer = generation.load_model_and_tokenizer(load_in_8bit=True)
    generated = generation.generate_responses(
        model,
        tokenizer,
        sample_instructions,
        num_return_sequences=config.NUM_RESPONSES_PER_INSTRUCTION,
    )
    with open(os.path.join(config.ARTIFACT_DIR, "processed_data.pkl"), "wb") as f:
        pickle.dump(generated, f)

    # 4) Rank with PairRM and build preference pairs.
    print("Loading PairRM and ranking candidate responses...")
    blender = preference.load_pairrm()
    ranks = preference.rank_candidates(blender, generated)
    pairs = preference.build_preference_pairs(generated, ranks)
    with open(os.path.join(config.ARTIFACT_DIR, "final_ordered_data.pkl"), "wb") as f:
        pickle.dump(pairs, f)

    dataset = preference.to_dataset(pairs)
    print(dataset)
    print("Sample preference pair:", pairs[0])

    # 5) Push to the Hub.
    print(f"Pushing dataset to {config.repo_id(config.PREFERENCE_DATASET_NAME)} ...")
    dataset.push_to_hub(config.PREFERENCE_DATASET_NAME)
    print("Done. Dataset pushed:")
    print(f"  https://huggingface.co/datasets/{config.repo_id(config.PREFERENCE_DATASET_NAME)}")


if __name__ == "__main__":
    main()
