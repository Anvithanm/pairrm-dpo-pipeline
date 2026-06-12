"""Build a DPO-style preference dataset from candidate responses using PairRM.

PairRM (via LLM-Blender) ranks the 5 candidate responses for each instruction.
The rank-1 response becomes ``chosen`` and the rank-5 response ``rejected``.
"""

import operator
from typing import Dict, List

from datasets import Dataset

import config


def load_pairrm():
    """Load the PairRM ranker via LLM-Blender."""
    import llm_blender

    blender = llm_blender.Blender()
    blender.loadranker(config.PAIRRM_RANKER)
    return blender


def rank_candidates(blender, generated: List[Dict]) -> List[List[int]]:
    """Rank each instruction's candidate responses with PairRM.

    ``generated`` is the Part 1 format: ``{"instruction", "responses": [...]}``.
    Returns a list of rank lists (one per instruction).
    """
    inputs = [case["instruction"] for case in generated]
    candidates_texts = [case["responses"] for case in generated]
    return blender.rank(inputs, candidates_texts, return_scores=False, batch_size=1)


def build_preference_pairs(generated: List[Dict], ranks) -> List[Dict]:
    """Turn ranked candidates into ``{prompt, chosen, rejected}`` triples."""
    inputs = [case["instruction"] for case in generated]
    candidates_texts = [case["responses"] for case in generated]

    # Pair each candidate with its rank and sort ascending (rank 1 = best).
    ordered = [
        {
            "instruction": ip,
            "responses": sorted(
                [{"response": can, "rank": rnk} for can, rnk in zip(candidates, rank_list)],
                key=operator.itemgetter("rank"),
            ),
        }
        for ip, candidates, rank_list in zip(inputs, candidates_texts, ranks)
    ]

    pairs = []
    for sample in ordered:
        pairs.append(
            {
                "prompt": sample["instruction"],
                "chosen": sample["responses"][0]["response"],   # rank 1
                "rejected": sample["responses"][-1]["response"],  # rank 5
            }
        )
    return pairs


def to_dataset(pairs: List[Dict]) -> Dataset:
    """Convert the list of preference pairs into a HF ``Dataset``."""
    return Dataset.from_list(pairs)
