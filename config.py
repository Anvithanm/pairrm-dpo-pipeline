"""Central configuration for the PairRM + DPO pipeline.

All tunable knobs (model names, sampling sizes, generation params, DPO
hyperparameters) live here so the scripts in ``scripts/`` stay declarative.
"""

import os

# --------------------------------------------------------------------------- #
# Models & datasets
# --------------------------------------------------------------------------- #
BASE_MODEL = "mistralai/Mistral-7B-Instruct-v0.2"
PAIRRM_RANKER = "llm-blender/PairRM"
LIMA_DATASET = "GAIR/lima"

# Hugging Face account used when pushing artifacts. Falls back to env var.
HF_USERNAME = os.environ.get("HF_USERNAME", "Anvithah")

# Names of the artifacts we push to the Hub (repo = HF_USERNAME/<name>).
PREFERENCE_DATASET_NAME = "Lima_preference_dataset"
DPO_ADAPTER_NAME = "DPO_fine_tuned_model"

# Mistral chat template used in the model card.
PROMPT_TEMPLATE = "<s>[INST] {instruction} [/INST] Model answer:</s>"

# --------------------------------------------------------------------------- #
# Sampling
# --------------------------------------------------------------------------- #
NUM_TRAIN_INSTRUCTIONS = 50   # Part 1: instructions sampled from the train split
NUM_RESPONSES_PER_INSTRUCTION = 5
NUM_EVAL_INSTRUCTIONS = 10    # Part 2: held-out instructions from the test split
EVAL_SEED = 42

# --------------------------------------------------------------------------- #
# Generation parameters
# --------------------------------------------------------------------------- #
GEN_MAX_NEW_TOKENS = 150
GEN_TEMPERATURE = 0.7
GEN_TOP_K = 50
GEN_TOP_P = 0.95

# --------------------------------------------------------------------------- #
# DPO / LoRA hyperparameters
# --------------------------------------------------------------------------- #
LORA_R = 32
LORA_ALPHA = 64
LORA_DROPOUT = 0.05
LORA_TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
    "lm_head",
]

DPO_BETA = 0.1
DPO_MAX_STEPS = 50
DPO_LEARNING_RATE = 2e-5
DPO_BATCH_SIZE = 1
DPO_GRAD_ACCUM = 4
DPO_LOGGING_STEPS = 5
DPO_MAX_LENGTH = 256
DPO_MAX_TARGET_LENGTH = 256
DPO_MAX_PROMPT_LENGTH = 128
DPO_OUTPUT_DIR = "./output"

# --------------------------------------------------------------------------- #
# Local artifact paths
# --------------------------------------------------------------------------- #
ARTIFACT_DIR = "artifacts"
LOCAL_ADAPTER_DIR = "DPO_fine_tuned_model"


def repo_id(name: str) -> str:
    """Return the fully-qualified Hub repo id ``<user>/<name>``."""
    return f"{HF_USERNAME}/{name}"
