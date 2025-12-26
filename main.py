from claude_do import claude_do, claude_implement, ClaudeDoArgument
from datetime import datetime
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Model:
    release_date: datetime
    name: str
    context_length_tokens: int


MODELS = [
    Model(datetime(2019, 2, 14), "gpt2", 1024),
    Model(datetime(2020, 5, 28), "davinci_002", 16385),
    Model(datetime(2022, 3, 15), "gpt_3_5_turbo_instruct", 16_385),
    Model(datetime(2023, 3, 14), "gpt_4", 8192),
    Model(datetime(2023, 11, 6), "gpt_4_1106", 128_000),
    Model(datetime(2024, 1, 25), "gpt_4_0125", 128_000),
    Model(datetime(2024, 3, 4), "claude_3_opus", 200_000),
    Model(datetime(2024, 4, 9), "gpt_4_turbo", 128_000),
    Model(datetime(2024, 5, 13), "gpt_4o", 128_000),
    Model(datetime(2024, 6, 7), "qwen_2_72b", 131_072),
    Model(datetime(2024, 6, 20), "claude_3_5_sonnet", 200_000),
    Model(datetime(2024, 9, 12), "o1_preview", 128_000),
    Model(datetime(2024, 9, 19), "qwen_2_5_72b", 128_000),
    Model(datetime(2024, 10, 22), "claude_3_5_sonnet_20241022", 200_000),
    Model(datetime(2024, 12, 5), "o1_elicited", 200_000),
    Model(datetime(2024, 12, 26), "deepseek_v3", 128_000),
    Model(datetime(2025, 1, 20), "deepseek_r1", 128_000),
    Model(datetime(2025, 2, 24), "claude_3_7_sonnet", 200_000),
    Model(datetime(2025, 3, 24), "deepseek_v3_0324", 128_000),
    Model(datetime(2025, 4, 16), "o3", 200_000),
    Model(datetime(2025, 4, 16), "o4-mini", 200_000),
    Model(datetime(2025, 5, 22), "claude_4_opus", 200_000),
    Model(datetime(2025, 5, 22), "claude_4_sonnet", 1_000_000),
    Model(datetime(2025, 5, 28), "deepseek_r1_0528", 128_000),
    Model(datetime(2025, 6, 5), "gemini_2_5_pro_preview", 1_000_000),
    Model(datetime(2025, 7, 9), "grok_4", 256_000),
    Model(datetime(2025, 8, 5), "claude_4_1_opus", 200_000),
    Model(datetime(2025, 8, 5), "gpt-oss-120b", 131_072),
    Model(datetime(2025, 8, 7), "gpt_5", 400_000),
    Model(datetime(2025, 9, 29), "claude_sonnet_4_5", 1_000_000),
    Model(datetime(2025, 11, 6), "kimi_k2_thinking", 250_000),
    Model(datetime(2025, 11, 18), "gemini_3", 1_000_000),
    Model(datetime(2025, 11, 19), "gpt_5_1_codex_max", 400_000),
    Model(datetime(2025, 11, 24), "claude_opus_4_5", 200_000),
]


@dataclass(frozen=True, slots=True)
class ConfidenceInterval:
    confidence_level: float
    observed: float
    lower: float
    upper: float


@claude_implement(
    context_definitions=[ConfidenceInterval],
    generated_code_filename="prettify_confidence_interval.py",
)
def prettify(confidence_interval: ConfidenceInterval) -> str: ...


@dataclass(frozen=True, slots=True)
class ConfidenceIntervalOnExponential:
    """
    y = a * exp(b * x)
    """

    a: ConfidenceInterval
    b: ConfidenceInterval


@claude_implement(
    context_definitions=[ConfidenceInterval, ConfidenceIntervalOnExponential],
    generated_code_filename="doubling_time.py",
)
def doubling_time(
    exponential: ConfidenceIntervalOnExponential,
) -> ConfidenceInterval: ...


@claude_implement(
    context_definitions=[ConfidenceInterval, ConfidenceIntervalOnExponential],
    generated_code_filename="fit_exponential.py",
)
def fit_exponential(
    data: list[tuple[float, float]], confidence_level: float = 0.95
) -> ConfidenceIntervalOnExponential: ...


def main():
    EPOCH = datetime(2019, 1, 1)

    release_days_since_epoch_and_context_length: list[tuple[float, float]] = [
        (
            (model.release_date - EPOCH).days,
            float(model.context_length_tokens),
        )
        for model in MODELS
    ]

    exponential_fits = [
        fit_exponential(
            data=release_days_since_epoch_and_context_length,
            confidence_level=confidence_level,
        )
        for confidence_level in [0.8, 0.95]
    ]

    for exponential_fit in exponential_fits:
        print("Doubling time in days:", prettify(doubling_time(exponential_fit)))

    claude_do(
        """
        Plot using plotly a graph with:
        - x axis has title "Release Date"
        - y axis has title "Context Length" and is log scale
        - a point per model with the model name written next to it, please position the text smartly to minimize text overlapping
        - the exponential best fit and confidence intervals on the graph with appropriate legend saying what it is and what the confidence level is
        - the title is "Context lengths of frontier models over time."
        - save the figure and don't .show() it
        """,
        models=MODELS,
        best_exponential_fits=ClaudeDoArgument(
            value=exponential_fits,
            description=f"best exponential fit of the form y = a * exp(b * x) where y is the context length and x is the number of days from {EPOCH} to the model release date. they have different confidence levels, you should plot all the confidence intervals and assert that the 'observed' intervals are the same (i.e. only the error bars differ)",
        ),
        save_filename="figure.html",
        claude_do_context_definitions=[
            ConfidenceInterval,
            ConfidenceIntervalOnExponential,
        ],
        claude_do_generated_code_filename="plot.py",
    )


if __name__ == "__main__":
    main()
