"""Response generation with Mistral-7B-Instruct.

Loads the model (with bitsandbytes quantization) and generates completions for
a list of instructions using the Mistral chat template from the model card.
"""

from typing import Dict, List

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

import config


def load_model_and_tokenizer(model_name: str = config.BASE_MODEL, load_in_8bit: bool = False):
    """Load a causal LM and its tokenizer with bitsandbytes quantization.

    Part 1 (generation) used 8-bit; Parts 2+ (training / eval) used 4-bit.
    """
    if load_in_8bit:
        quantization_config = BitsAndBytesConfig(
            load_in_8bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    else:
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        trust_remote_code=True,
        quantization_config=quantization_config,
        device_map="auto",
    )
    return model, tokenizer


def _decode_answer(decoded: str) -> str:
    """Strip the prompt and keep only the model's answer text."""
    return decoded.split("Model answer:")[-1].replace("\n", "").strip()


def generate_responses(
    model,
    tokenizer,
    instructions: List[str],
    num_return_sequences: int = 1,
    desc: str = "Generating Responses",
) -> List[Dict]:
    """Generate ``num_return_sequences`` responses for each instruction.

    Returns a list of dicts. With one sequence each dict is
    ``{"instruction": ..., "response": ...}``; with several it is
    ``{"instruction": ..., "responses": [...]}`` (the Part 1 format).
    """
    results = []
    for instruction in tqdm(instructions, desc=desc):
        text = config.PROMPT_TEMPLATE.format(instruction=instruction)
        inputs = tokenizer(text, return_tensors="pt")

        gen_kwargs = dict(
            max_new_tokens=config.GEN_MAX_NEW_TOKENS,
            do_sample=True,
            temperature=config.GEN_TEMPERATURE,
            top_k=config.GEN_TOP_K,
        )
        if num_return_sequences > 1:
            gen_kwargs["num_return_sequences"] = num_return_sequences
            gen_kwargs["top_p"] = config.GEN_TOP_P

        generated_ids = model.generate(**inputs, **gen_kwargs)
        decoded = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)

        if num_return_sequences > 1:
            responses = [_decode_answer(d) for d in decoded]
            results.append({"instruction": instruction, "responses": responses})
        else:
            results.append(
                {"instruction": instruction, "response": _decode_answer(decoded[0])}
            )
    return results
