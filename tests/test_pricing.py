from labnorm.pricing import estimate_model_cost


def test_flash_price_includes_reasoning_as_output() -> None:
    estimate = estimate_model_cost(
        "gemini-3.5-flash",
        {
            "prompt_tokens": 1_000_000,
            "completion_tokens": 500_000,
            "reasoning_tokens": 500_000,
        },
    )

    assert estimate["estimated_cost_usd"] == 10.5


def test_unknown_model_does_not_claim_zero_cost() -> None:
    estimate = estimate_model_cost("unknown", {"prompt_tokens": 100})

    assert estimate["estimated_cost_usd"] is None


def test_gemma_ai_studio_free_tier_is_reported() -> None:
    estimate = estimate_model_cost(
        "gemma-4-26b-a4b-it",
        {"prompt_tokens": 1007, "completion_tokens": 4263},
    )

    assert estimate["estimated_cost_usd"] == 0
    assert estimate["pricing_label"] == "Google AI Studio free tier"
