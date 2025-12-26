
import math
from dataclasses import dataclass


def doubling_time(exponential: ConfidenceIntervalOnExponential) -> ConfidenceInterval:
    """
    Calculate the doubling time from an exponential model y = a * exp(b * x).
    
    Doubling time = ln(2) / b
    
    Args:
        exponential: ConfidenceIntervalOnExponential containing confidence intervals for a and b
        
    Returns:
        ConfidenceInterval for the doubling time
    """
    # Type assertions
    assert isinstance(exponential, ConfidenceIntervalOnExponential), \
        f"Expected ConfidenceIntervalOnExponential, got {type(exponential)}"
    
    b_ci = exponential.b
    
    # Validate that b is a ConfidenceInterval
    assert isinstance(b_ci, ConfidenceInterval), \
        f"Expected b to be ConfidenceInterval, got {type(b_ci)}"
    
    # Validate ConfidenceInterval fields
    assert isinstance(b_ci.confidence_level, (int, float)), \
        f"Expected confidence_level to be numeric, got {type(b_ci.confidence_level)}"
    assert isinstance(b_ci.observed, (int, float)), \
        f"Expected observed to be numeric, got {type(b_ci.observed)}"
    assert isinstance(b_ci.lower, (int, float)), \
        f"Expected lower to be numeric, got {type(b_ci.lower)}"
    assert isinstance(b_ci.upper, (int, float)), \
        f"Expected upper to be numeric, got {type(b_ci.upper)}"
    
    # Validate interval ordering
    assert b_ci.lower <= b_ci.observed <= b_ci.upper, \
        f"Invalid confidence interval: lower ({b_ci.lower}) <= observed ({b_ci.observed}) <= upper ({b_ci.upper}) must hold"
    
    # Check that b values don't cross zero (which would make doubling time undefined at zero)
    assert b_ci.lower * b_ci.upper > 0, \
        f"Confidence interval for b crosses or includes zero: [{b_ci.lower}, {b_ci.upper}]. Doubling time is undefined at b=0."
    
    # Check that observed b is not zero
    assert b_ci.observed != 0, \
        "Observed value of b is zero. Doubling time is undefined."
    
    ln2 = math.log(2)
    
    # Calculate doubling time for observed value
    observed_doubling_time = ln2 / b_ci.observed
    
    # Since f(b) = ln(2) / b is monotonically decreasing (for b > 0 or b < 0),
    # the bounds are inverted:
    # - lower bound of b maps to upper bound of doubling time
    # - upper bound of b maps to lower bound of doubling time
    
    dt_from_lower_b = ln2 / b_ci.lower
    dt_from_upper_b = ln2 / b_ci.upper
    
    # The lower doubling time comes from the larger |b|, and upper from smaller |b|
    # Since the function is decreasing, we swap:
    lower_doubling_time = dt_from_upper_b
    upper_doubling_time = dt_from_lower_b
    
    # Ensure proper ordering (should be automatic given the math, but let's verify)
    if lower_doubling_time > upper_doubling_time:
        lower_doubling_time, upper_doubling_time = upper_doubling_time, lower_doubling_time
    
    return ConfidenceInterval(
        confidence_level=b_ci.confidence_level,
        observed=observed_doubling_time,
        lower=lower_doubling_time,
        upper=upper_doubling_time
    )
