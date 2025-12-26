
import datetime
from dataclasses import dataclass
import plotly.graph_objects as go
import numpy as np


def do_the_thing(models, best_exponential_fits, save_filename):
    """
    Plot using plotly a graph with:
    - x axis has title "date"
    - y axis has title "context length" and is log scale
    - a point per model with the model name written next to it, please position the text smartly to minimize text overlapping
    - the exponential best fit and confidence intervals on the graph with appropriate legend saying what it is and what the confidence level is
    - the title is "Context lengths of frontier models over time."
    - save the figure and don't .show() it
    """
    # Type assertions for models
    assert isinstance(models, list), f"models must be a list, got {type(models)}"
    for model in models:
        assert hasattr(model, 'release_date'), f"Each model must have 'release_date' attribute"
        assert hasattr(model, 'name'), f"Each model must have 'name' attribute"
        assert hasattr(model, 'context_length_tokens'), f"Each model must have 'context_length_tokens' attribute"
        assert isinstance(model.release_date, datetime.datetime), f"release_date must be datetime, got {type(model.release_date)}"
        assert isinstance(model.name, str), f"name must be str, got {type(model.name)}"
        assert isinstance(model.context_length_tokens, (int, float)), f"context_length_tokens must be numeric, got {type(model.context_length_tokens)}"
    
    # Type assertions for best_exponential_fits
    assert isinstance(best_exponential_fits, list), f"best_exponential_fits must be a list, got {type(best_exponential_fits)}"
    assert len(best_exponential_fits) > 0, "best_exponential_fits must not be empty"
    
    for fit in best_exponential_fits:
        assert hasattr(fit, 'a') and hasattr(fit, 'b'), f"Each fit must have 'a' and 'b' attributes"
        assert hasattr(fit.a, 'confidence_level') and hasattr(fit.a, 'observed') and hasattr(fit.a, 'lower') and hasattr(fit.a, 'upper'), "fit.a must have ConfidenceInterval attributes"
        assert hasattr(fit.b, 'confidence_level') and hasattr(fit.b, 'observed') and hasattr(fit.b, 'lower') and hasattr(fit.b, 'upper'), "fit.b must have ConfidenceInterval attributes"
    
    # Assert that all observed values are the same across fits
    observed_a = best_exponential_fits[0].a.observed
    observed_b = best_exponential_fits[0].b.observed
    for fit in best_exponential_fits:
        assert fit.a.observed == observed_a, f"All fits must have the same observed 'a' value. Expected {observed_a}, got {fit.a.observed}"
        assert fit.b.observed == observed_b, f"All fits must have the same observed 'b' value. Expected {observed_b}, got {fit.b.observed}"
    
    # Type assertion for save_filename
    assert isinstance(save_filename, str), f"save_filename must be a string, got {type(save_filename)}"
    
    # Reference date for x-axis calculation
    reference_date = datetime.datetime(2019, 1, 1, 0, 0, 0)
    
    # Extract data from models
    dates = [model.release_date for model in models]
    context_lengths = [model.context_length_tokens for model in models]
    names = [model.name for model in models]
    
    # Calculate days from reference date
    days_from_ref = [(d - reference_date).total_seconds() / (24 * 3600) for d in dates]
    
    # Create figure
    fig = go.Figure()
    
    # Add scatter points for models
    fig.add_trace(go.Scatter(
        x=dates,
        y=context_lengths,
        mode='markers',
        name='Models',
        marker=dict(size=10, color='blue'),
        text=names,
        hovertemplate='%{text}<br>Date: %{x}<br>Context Length: %{y}<extra></extra>'
    ))
    
    # Smart text positioning to minimize overlap
    # Sort models by date for positioning logic
    sorted_indices = sorted(range(len(dates)), key=lambda i: (dates[i], context_lengths[i]))
    
    # Determine text positions based on local context
    text_positions = []
    for i, model in enumerate(models):
        # Default position
        pos = 'top right'
        
        # Check for nearby models and adjust
        current_date = dates[i]
        current_length = context_lengths[i]
        
        # Count models above and below at similar dates
        above_count = 0
        below_count = 0
        left_count = 0
        right_count = 0
        
        for j, other_model in enumerate(models):
            if i == j:
                continue
            date_diff = abs((dates[j] - current_date).total_seconds() / (24 * 3600))
            if date_diff < 180:  # Within 6 months
                if context_lengths[j] > current_length:
                    above_count += 1
                else:
                    below_count += 1
                if dates[j] < current_date:
                    left_count += 1
                else:
                    right_count += 1
        
        # Choose position based on crowding
        if above_count > below_count:
            if left_count > right_count:
                pos = 'bottom right'
            else:
                pos = 'bottom left'
        else:
            if left_count > right_count:
                pos = 'top right'
            else:
                pos = 'top left'
        
        text_positions.append(pos)
    
    # Add text annotations for each model
    for i, model in enumerate(models):
        fig.add_annotation(
            x=dates[i],
            y=context_lengths[i],
            text=names[i],
            showarrow=False,
            xanchor='left' if 'right' in text_positions[i] else 'right',
            yanchor='bottom' if 'top' in text_positions[i] else 'top',
            font=dict(size=9),
            xshift=5 if 'right' in text_positions[i] else -5,
            yshift=5 if 'top' in text_positions[i] else -5
        )
    
    # Generate x values for the fit curves
    min_date = min(dates)
    max_date = max(dates)
    # Extend range a bit for visualization
    date_range_days = (max_date - min_date).total_seconds() / (24 * 3600)
    extend_days = date_range_days * 0.05
    
    min_days = (min_date - reference_date).total_seconds() / (24 * 3600) - extend_days
    max_days = (max_date - reference_date).total_seconds() / (24 * 3600) + extend_days
    
    x_days = np.linspace(min_days, max_days, 200)
    x_dates = [reference_date + datetime.timedelta(days=float(d)) for d in x_days]
    
    # Plot the best fit line (using observed values)
    a_observed = best_exponential_fits[0].a.observed
    b_observed = best_exponential_fits[0].b.observed
    y_fit = a_observed * np.exp(b_observed * x_days)
    
    fig.add_trace(go.Scatter(
        x=x_dates,
        y=y_fit,
        mode='lines',
        name='Exponential fit (y = a·exp(b·x))',
        line=dict(color='red', width=2)
    ))
    
    # Sort fits by confidence level (higher confidence = narrower interval, plot last/on top)
    sorted_fits = sorted(best_exponential_fits, key=lambda f: f.a.confidence_level, reverse=True)
    
    # Color palette for confidence intervals
    colors = ['rgba(255, 0, 0, 0.1)', 'rgba(255, 100, 0, 0.15)', 'rgba(255, 150, 0, 0.2)', 
              'rgba(255, 200, 0, 0.25)', 'rgba(200, 200, 0, 0.3)']
    
    # Plot confidence intervals
    for idx, fit in enumerate(sorted_fits):
        confidence_level = fit.a.confidence_level
        
        # For confidence intervals on exponential, we compute bounds
        # Using the lower and upper bounds on a and b
        # Conservative approach: use combinations that give widest bounds
        a_lower, a_upper = fit.a.lower, fit.a.upper
        b_lower, b_upper = fit.b.lower, fit.b.upper
        
        # Compute upper and lower bounds for y
        # Since y = a * exp(b * x), and a, b are positive, and x (days) is positive:
        # Upper bound: a_upper * exp(b_upper * x)
        # Lower bound: a_lower * exp(b_lower * x)
        y_upper = a_upper * np.exp(b_upper * x_days)
        y_lower = a_lower * np.exp(b_lower * x_days)
        
        color_idx = idx % len(colors)
        fill_color = colors[color_idx]
        
        # Add filled area for confidence interval
        fig.add_trace(go.Scatter(
            x=list(x_dates) + list(reversed(x_dates)),
            y=list(y_upper) + list(reversed(y_lower)),
            fill='toself',
            fillcolor=fill_color,
            line=dict(color='rgba(255,255,255,0)'),
            name=f'{int(confidence_level * 100)}% Confidence Interval',
            hoverinfo='skip'
        ))
    
    # Update layout
    fig.update_layout(
        title='Context lengths of frontier models over time.',
        xaxis_title='date',
        yaxis_title='context length',
        yaxis_type='log',
        showlegend=True,
        legend=dict(
            yanchor='top',
            y=0.99,
            xanchor='left',
            x=0.01
        ),
        hovermode='closest'
    )
    
    # Save the figure
    fig.write_html(save_filename)
