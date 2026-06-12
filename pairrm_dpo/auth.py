"""Hugging Face authentication helpers.

The token is read from the ``HF_TOKEN`` environment variable (optionally loaded
from a local ``.env`` file). It is never hard-coded in source — see ``.env.example``.
"""

import os

from huggingface_hub import login


def hf_login() -> str:
    """Log in to the Hugging Face Hub using the ``HF_TOKEN`` env var.

    Returns the token so callers can pass it to ``push_to_hub`` if needed.
    """
    # Load a local .env if python-dotenv is available (optional dependency).
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError(
            "HF_TOKEN is not set. Copy .env.example to .env and add your token, "
            "or `export HF_TOKEN=...` before running."
        )

    login(token=token)
    return token
