"""Which model answers. One function, any provider.

    MODEL=fake                          offline stand-in, no key
    MODEL=anthropic:<model>             ANTHROPIC_API_KEY
    MODEL=openai:<model>                OPENAI_API_KEY
    MODEL=openrouter:<provider>/<model> OPENROUTER_API_KEY (one key, many models)

Design: the Strategy pattern. Nothing else in the code names a provider, so
switching models is a configuration change, not a code change.
"""
from __future__ import annotations

import os

from langchain.chat_models import init_chat_model

from .config import settings
from .fake_model import FakeModel

PROVIDERS = {"anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY",
             "openrouter": "OPENROUTER_API_KEY", "nvidia_nim": "NVIDIA_NIM_API_KEY"}


def get_model(name: str | None = None):
    """Build the chat model named by MODEL (or `name`)."""
    name = name or settings().model
    if name == "fake":
        return FakeModel()
    if ":" in name:
        provider = name.split(":", 1)[0]
    else:
        provider = name.split("/", 1)[0]
    if provider not in PROVIDERS:
        raise ValueError(f"Unknown provider in MODEL={name!r}. "
                         f"Use one of: fake, {', '.join(PROVIDERS)}.")
    try:
        if provider == "nvidia_nim":
            parts = name.split("/", 2)
            model_id = "/".join(parts[1:3]) if len(parts) >= 3 else name
            return init_chat_model(
                model_id,
                model_provider="nvidia",
                nvidia_api_key=os.getenv("NVIDIA_NIM_API_KEY"),
                temperature=0,
            )
        return init_chat_model(name, temperature=0, max_retries=2)
    except Exception:
        return None


def describe(model) -> str:
    """A short label for the UI."""
    if isinstance(model, FakeModel):
        return "FakeModel (offline, no key)"
    return str(getattr(model, "model", getattr(model, "model_name", model)))
