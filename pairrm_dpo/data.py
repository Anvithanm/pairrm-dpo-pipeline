"""Lima dataset loading and instruction extraction/sampling.

In the Lima dataset each example holds a ``conversations`` list whose first
element is the instruction (the question) and the rest are responses. We keep
only the instructions.
"""

import random
from typing import List

from datasets import load_dataset

import config


def load_lima():
    """Load the GAIR/lima dataset (has ``train`` and ``test`` splits)."""
    return load_dataset(config.LIMA_DATASET)


def extract_instructions(lima_ds, split: str) -> List[str]:
    """Return the list of instructions (first turn) from a Lima split."""
    instructions = []
    for example in lima_ds[split]:
        instructions.append(example["conversations"][0])
    return instructions


def sample_train_instructions(lima_ds, n: int = config.NUM_TRAIN_INSTRUCTIONS) -> List[str]:
    """Randomly sample ``n`` instructions from the train split (Part 1)."""
    instructions = extract_instructions(lima_ds, "train")
    return random.sample(instructions, n)


def sample_eval_instructions(
    lima_ds,
    n: int = config.NUM_EVAL_INSTRUCTIONS,
    seed: int = config.EVAL_SEED,
) -> List[str]:
    """Sample ``n`` held-out instructions from the test split (Part 2).

    Uses a fixed seed so the held-out evaluation set is reproducible.
    """
    instructions = extract_instructions(lima_ds, "test")
    random.seed(seed)
    return random.sample(instructions, n)
