"""Validate the fixed methodological choices of this research project."""
from __future__ import annotations


FIXED_ANALYSIS_SETTINGS = {
    "outcome": "visit",
    "confidence_level": 0.95,
    "qini_negative_effect": True,
    "test_fraction": 0.2,
    "validation_fraction": 0.2,
    "bootstrap_repetitions": 2000,
    "top_fractions": [0.1, 0.3, 0.5, 1.0],
    "selection_metric": "mean_normalized_qini_across_two_campaigns_on_validation",
    "final_fit": "train_plus_validation_after_configuration_selection",
    "tie_policy": "Qini: whole score blocks with linear interpolation; top-k: fractional weights within cutoff ties",
    "subgroups": ["Men only", "Women only", "Both"],
}


def validate_analysis_plan(plan):
    """Reject method settings that this project's calculations do not implement.

    These fields record a fixed research design, rather than a general-purpose
    method-selection API. Forest settings and seed are read by the fitting code.
    """
    for key, expected in FIXED_ANALYSIS_SETTINGS.items():
        actual = plan.get(key)
        if type(actual) is not type(expected) or actual != expected:
            raise ValueError(
                f"Unsupported analysis setting {key}={actual!r}. "
                f"This research design requires {key}={expected!r}. "
                "A different design requires updating the calculations, figures and report together."
            )
