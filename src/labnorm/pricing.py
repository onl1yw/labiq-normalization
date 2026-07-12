from __future__ import annotations

from typing import Any


PRICING_SOURCE = "https://ai.google.dev/gemini-api/docs/pricing"

MODEL_RATES = {
    "gemma-4-26b-a4b-it": {
        "input_per_million": 0.0,
        "output_per_million": 0.0,
        "label": "Google AI Studio free tier",
    },
    "gemini-embedding-2": {
        "input_per_million": 0.20,
        "output_per_million": 0.0,
        "label": "Google paid list price",
    },
    "gemini-3.5-flash": {
        "input_per_million": 1.50,
        "output_per_million": 9.00,
        "label": "Google paid list price",
    },
}


def estimate_model_cost(model: str, usage: dict[str, Any]) -> dict[str, Any]:
    rates = MODEL_RATES.get(model)
    if rates is None:
        return {
            "estimated_cost_usd": None,
            "pricing_label": "Price is not configured",
            "pricing_source": PRICING_SOURCE,
        }
    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    completion_tokens = int(usage.get("completion_tokens") or 0)
    reasoning_tokens = int(usage.get("reasoning_tokens") or 0)
    cost = (
        prompt_tokens * rates["input_per_million"]
        + (completion_tokens + reasoning_tokens) * rates["output_per_million"]
    ) / 1_000_000
    return {
        "estimated_cost_usd": round(cost, 6),
        "pricing_label": rates["label"],
        "pricing_source": PRICING_SOURCE,
        "input_per_million_usd": rates["input_per_million"],
        "output_per_million_usd": rates["output_per_million"],
    }
