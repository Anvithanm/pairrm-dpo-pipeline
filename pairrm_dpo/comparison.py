"""Compare original vs DPO-fine-tuned model completions side by side."""

from typing import Dict, List

import pandas as pd


def build_comparison(original: List[Dict], dpo: List[Dict]) -> List[Dict]:
    """Zip original and DPO responses into comparison rows.

    Both inputs are in the single-response format
    (``{"instruction", "response"}``) produced by ``generate_responses``.
    """
    return [
        {
            "instruction": og["instruction"],
            "original_model_response": og["response"],
            "dpo_fine_tuned_model_response": dp["response"],
        }
        for og, dp in zip(original, dpo)
    ]


def to_dataframe(comparison: List[Dict]) -> pd.DataFrame:
    """Build a pandas DataFrame and show full cell contents."""
    df = pd.DataFrame(comparison)
    pd.set_option("display.max_colwidth", None)
    return df
