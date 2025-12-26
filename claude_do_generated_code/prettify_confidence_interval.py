
from dataclasses import dataclass


def prettify(confidence_interval: ConfidenceInterval) -> str:
    """
    Convert a ConfidenceInterval to a human-readable string representation.
    
    Args:
        confidence_interval: A ConfidenceInterval object containing confidence_level,
                           observed value, lower bound, and upper bound.
    
    Returns:
        A formatted string representation of the confidence interval.
    """
    # Type assertion for the input
    assert isinstance(confidence_interval, ConfidenceInterval), (
        f"Expected confidence_interval to be a ConfidenceInterval, "
        f"got {type(confidence_interval).__name__}"
    )
    
    # Extract values
    confidence_level = confidence_interval.confidence_level
    observed = confidence_interval.observed
    lower = confidence_interval.lower
    upper = confidence_interval.upper
    
    # Assert types of all fields
    assert isinstance(confidence_level, (int, float)), (
        f"Expected confidence_level to be a number, got {type(confidence_level).__name__}"
    )
    assert isinstance(observed, (int, float)), (
        f"Expected observed to be a number, got {type(observed).__name__}"
    )
    assert isinstance(lower, (int, float)), (
        f"Expected lower to be a number, got {type(lower).__name__}"
    )
    assert isinstance(upper, (int, float)), (
        f"Expected upper to be a number, got {type(upper).__name__}"
    )
    
    # Assert logical constraints
    assert lower <= upper, (
        f"Lower bound ({lower}) should be less than or equal to upper bound ({upper})"
    )
    assert 0 <= confidence_level <= 1, (
        f"Confidence level should be between 0 and 1, got {confidence_level}"
    )
    
    # Format the confidence level as a percentage
    # Convert to percentage (e.g., 0.95 -> 95%)
    confidence_percentage = confidence_level * 100
    
    # Format the percentage - remove decimal places if it's a whole number
    if confidence_percentage == int(confidence_percentage):
        confidence_str = f"{int(confidence_percentage)}%"
    else:
        confidence_str = f"{confidence_percentage:.1f}%"
    
    # Helper function to format numbers nicely
    def format_number(value: float) -> str:
        """Format a number, removing unnecessary trailing zeros."""
        if value == int(value) and abs(value) < 1e10:
            return str(int(value))
        else:
            # Format with reasonable precision
            formatted = f"{value:.6g}"
            return formatted
    
    observed_str = format_number(observed)
    lower_str = format_number(lower)
    upper_str = format_number(upper)
    
    # Create the prettified string
    # Format: "observed (confidence_level% CI: lower - upper)"
    result = f"{observed_str} ({confidence_str} CI: [{lower_str}, {upper_str}])"
    
    # Assert return type
    assert isinstance(result, str), f"Expected return type str, got {type(result).__name__}"
    
    return result
