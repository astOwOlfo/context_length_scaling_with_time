
import math
from dataclasses import dataclass


def fit_exponential(data: list[tuple[float, float]], confidence_level: float = 0.95) -> ConfidenceIntervalOnExponential:
    """
    Fit exponential model y = a * exp(b * x) to data using log-linearization.
    
    Args:
        data: List of (x, y) tuples where y > 0
        confidence_level: Confidence level for the intervals (default 0.95)
    
    Returns:
        ConfidenceIntervalOnExponential with confidence intervals for a and b
    """
    # Type assertions
    assert isinstance(data, list), f"data must be a list, got {type(data)}"
    assert all(
        isinstance(item, tuple) and 
        len(item) == 2 and 
        isinstance(item[0], (int, float)) and 
        isinstance(item[1], (int, float))
        for item in data
    ), "data must be a list of tuples of two floats"
    
    assert isinstance(confidence_level, (int, float)), f"confidence_level must be a float, got {type(confidence_level)}"
    assert 0 < confidence_level < 1, f"confidence_level must be between 0 and 1, got {confidence_level}"
    
    n = len(data)
    assert n >= 3, f"Need at least 3 data points for confidence intervals, got {n}"
    
    # Extract x and y values, transform y to log(y)
    x_vals = []
    log_y_vals = []
    for x, y in data:
        assert y > 0, f"All y values must be positive for exponential fit, got y={y} at x={x}"
        x_vals.append(float(x))
        log_y_vals.append(math.log(y))
    
    # Perform linear regression on (x, log(y))
    # Model: log(y) = ln(a) + b*x = c + b*x where c = ln(a)
    
    # Calculate means
    x_mean = sum(x_vals) / n
    log_y_mean = sum(log_y_vals) / n
    
    # Calculate sums for regression
    Sxx = sum((x - x_mean) ** 2 for x in x_vals)
    Sxy = sum((x_vals[i] - x_mean) * (log_y_vals[i] - log_y_mean) for i in range(n))
    
    assert Sxx > 0, "x values must have some variation (Sxx > 0)"
    
    # Regression coefficients for log(y) = c + b*x
    b_hat = Sxy / Sxx  # slope
    c_hat = log_y_mean - b_hat * x_mean  # intercept = ln(a)
    a_hat = math.exp(c_hat)
    
    # Calculate residuals and standard error of regression
    residuals = [log_y_vals[i] - (c_hat + b_hat * x_vals[i]) for i in range(n)]
    SSE = sum(r ** 2 for r in residuals)
    
    # Degrees of freedom
    df = n - 2
    assert df > 0, f"Need more than 2 data points for meaningful confidence intervals, got {n}"
    
    # Standard error of regression (for log-transformed model)
    s_squared = SSE / df
    s = math.sqrt(s_squared)
    
    # Standard errors of coefficients
    se_b = s / math.sqrt(Sxx)
    sum_x_squared = sum(x ** 2 for x in x_vals)
    se_c = s * math.sqrt(sum_x_squared / (n * Sxx))
    
    # Get t critical value
    t_crit = _t_critical(confidence_level, df)
    
    # Confidence interval for b (slope)
    b_lower = b_hat - t_crit * se_b
    b_upper = b_hat + t_crit * se_b
    
    # Confidence interval for c = ln(a), then transform to a
    c_lower = c_hat - t_crit * se_c
    c_upper = c_hat + t_crit * se_c
    
    # Transform confidence interval for c to confidence interval for a = exp(c)
    a_lower = math.exp(c_lower)
    a_upper = math.exp(c_upper)
    
    # Create ConfidenceInterval objects
    a_ci = ConfidenceInterval(
        confidence_level=confidence_level,
        observed=a_hat,
        lower=a_lower,
        upper=a_upper
    )
    
    b_ci = ConfidenceInterval(
        confidence_level=confidence_level,
        observed=b_hat,
        lower=b_lower,
        upper=b_upper
    )
    
    return ConfidenceIntervalOnExponential(a=a_ci, b=b_ci)


def _t_critical(confidence_level: float, df: int) -> float:
    """
    Calculate the critical t-value for a two-tailed test.
    Uses an approximation based on the normal distribution for large df,
    and a more accurate approximation for small df.
    """
    assert df > 0, f"Degrees of freedom must be positive, got {df}"
    
    alpha = 1 - confidence_level
    p = 1 - alpha / 2  # Upper tail probability for two-tailed
    
    # Use inverse normal CDF approximation, then adjust for t-distribution
    # For the normal distribution inverse CDF, use the approximation
    z = _norm_ppf(p)
    
    # Cornish-Fisher expansion to approximate t from z
    # For large df, t ≈ z
    # For smaller df, we need correction terms
    if df >= 1000:
        return z
    
    # More accurate approximation using the relationship between t and z
    # t ≈ z + (z^3 + z) / (4*df) + (5*z^5 + 16*z^3 + 3*z) / (96*df^2) + ...
    g1 = (z ** 3 + z) / 4
    g2 = (5 * z ** 5 + 16 * z ** 3 + 3 * z) / 96
    g3 = (3 * z ** 7 + 19 * z ** 5 + 17 * z ** 3 - 15 * z) / 384
    g4 = (79 * z ** 9 + 776 * z ** 7 + 1482 * z ** 5 - 1920 * z ** 3 - 945 * z) / 92160
    
    t = z + g1 / df + g2 / (df ** 2) + g3 / (df ** 3) + g4 / (df ** 4)
    
    return t


def _norm_ppf(p: float) -> float:
    """
    Approximate inverse of the standard normal CDF (percent point function).
    Uses the Abramowitz and Stegun approximation.
    """
    assert 0 < p < 1, f"Probability must be between 0 and 1, got {p}"
    
    if p < 0.5:
        return -_norm_ppf(1 - p)
    
    if p == 0.5:
        return 0.0
    
    # Rational approximation for upper tail
    # For 0.5 < p < 1
    t = math.sqrt(-2 * math.log(1 - p))
    
    # Coefficients for the rational approximation
    c0 = 2.515517
    c1 = 0.802853
    c2 = 0.010328
    d1 = 1.432788
    d2 = 0.189269
    d3 = 0.001308
    
    z = t - (c0 + c1 * t + c2 * t ** 2) / (1 + d1 * t + d2 * t ** 2 + d3 * t ** 3)
    
    return z
