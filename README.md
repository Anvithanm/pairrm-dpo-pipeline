# pairrm-dpo-pipeline

> Fine-tune an LLM with DPO using a preference dataset built entirely from scratch — no human annotations required.

This project implements a two-stage pipeline: generate a preference dataset with **[PairRM](https://huggingface.co/llm-blender/PairRM)**, then preference-tune **Mistral-7B-Instruct-v0.2** with **Direct Preference Optimization (DPO)** — the training recipe behind several top models on [Alpaca Eval](https://tatsu-lab.github.io/alpaca_eval/).

## Pipeline Overview

```
Lima instructions  ──►  Mistral (5 responses each)  ──►  PairRM ranking  ──►  {chosen, rejected}  ──►  DPO fine-tune
```

**Part 1 — Build preference dataset**

1. Sample 50 instructions from the [Lima](https://huggingface.co/datasets/GAIR/lima) train split
2. Generate 5 candidate responses per instruction with Mistral-7B-Instruct
3. Rank all 5 responses with PairRM → take rank 1 as `chosen`, rank 5 as `rejected`
4. Push the resulting dataset to the Hugging Face Hub

**Part 2 — DPO fine-tune & evaluate**

1. Fine-tune Mistral with a LoRA adapter on the Part 1 dataset using DPO
2. Push the PEFT adapter to the Hub
3. Sample 10 held-out instructions (Lima test split) and compare completions from the base vs. fine-tuned model

## Project Layout

```
config.py                              # model names, sampling sizes, hyperparameters
pairrm_dpo/
  auth.py                              # HF login from HF_TOKEN env var
  data.py                              # Lima loading & instruction sampling
  generation.py                        # Mistral loading + response generation
  preference.py                        # PairRM ranking → {prompt, chosen, rejected}
  dpo.py                               # LoRA + DPO training
  comparison.py                        # base vs. DPO comparison DataFrame
scripts/
  part1_build_preference_dataset.py
  part2_train_dpo.py
  part2_compare_models.py
```

## Requirements

- A CUDA GPU (models use bitsandbytes 4-bit quantization)
- A Hugging Face account with write access (to push the dataset and adapter)

## Setup

```bash
pip install -r requirements.txt

cp .env.example .env   # add your HF token and username
```

`.env`:
```
HF_TOKEN=hf_xxx             # needs write access
HF_USERNAME=your_username   # artifacts are pushed to <username>/<repo>
```

## Usage

Run the three scripts in order:

```bash
# Part 1: build the preference dataset and push to Hub
python scripts/part1_build_preference_dataset.py

# Part 2a: DPO fine-tune and push the LoRA adapter to Hub
python scripts/part2_train_dpo.py

# Part 2b: compare base model vs. fine-tuned model on held-out instructions
python scripts/part2_compare_models.py
```

## Output Artifacts

After running the pipeline, two artifacts are pushed to your Hugging Face account:

| Artifact | URL |
|---|---|
| Preference dataset | `https://huggingface.co/datasets/<HF_USERNAME>/Lima_preference_dataset` |
| DPO LoRA adapter | `https://huggingface.co/<HF_USERNAME>/DPO_fine_tuned_model` |

## Final Results
![Comparison Results](assets/comparision_result.png)

## References

This project is based on two papers:

- **PairRM** — Jiang et al., *LLM-Blender: Ensembling Large Language Models with Pairwise Ranking and Generative Fusion*, ACL 2023. [[paper]](https://arxiv.org/abs/2306.02561)
- **DPO** — Rafailov et al., *Direct Preference Optimization: Your Language Model is Secretly a Reward Model*, NeurIPS 2023. [[paper]](https://arxiv.org/abs/2305.18290)
