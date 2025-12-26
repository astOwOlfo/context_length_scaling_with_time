
import datetime
from dataclasses import dataclass
import plotly.graph_objects as go
import numpy as np


def do_the_thing(models, best_exponential_fits, save_filename):
    """
    Plot using plotly a graph with:
    - x axis has title "Release Date"
    - y axis has title "Context Length" and is log scale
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
        assert hasattr(fit, 'a'), f"Each fit must have 'a' attribute"
        assert hasattr(fit, 'b'), f"Each fit must have 'b' attribute"
        assert hasattr(fit.a, 'confidence_level'), f"fit.a must have 'confidence_level'"
        assert hasattr(fit.a, 'observed'), f"fit.a must have 'observed'"
        assert hasattr(fit.a, 'lower'), f"fit.a must have 'lower'"
        assert hasattr(fit.a, 'upper'), f"fit.a must have 'upper'"
        assert hasattr(fit.b, 'confidence_level'), f"fit.b must have 'confidence_level'"
        assert hasattr(fit.b, 'observed'), f"fit.b must have 'observed'"
        assert hasattr(fit.b, 'lower'), f"fit.b must have 'lower'"
        assert hasattr(fit.b, 'upper'), f"fit.b must have 'upper'"
    
    # Assert that 'observed' values are the same across all fits
    first_a_observed = best_exponential_fits[0].a.observed
    first_b_observed = best_exponential_fits[0].b.observed
    for fit in best_exponential_fits:
        assert fit.a.observed == first_a_observed, f"All fits must have same observed 'a' value. Expected {first_a_observed}, got {fit.a.observed}"
        assert fit.b.observed == first_b_observed, f"All fits must have same observed 'b' value. Expected {first_b_observed}, got {fit.b.observed}"
    
    # Type assertion for save_filename
    assert isinstance(save_filename, str), f"save_filename must be str, got {type(save_filename)}"
    
    # Reference date for x calculation
    reference_date = datetime.datetime(2019, 1, 1, 0, 0, 0)
    
    # Extract data from models
    release_dates = [model.release_date for model in models]
    context_lengths = [model.context_length_tokens for model in models]
    names = [model.name for model in models]
    
    # Calculate days from reference date for each model
    days_from_ref = [(rd - reference_date).total_seconds() / (24 * 3600) for rd in release_dates]
    
    # Create figure
    fig = go.Figure()
    
    # Sort fits by confidence level (highest first) so we plot wider intervals first
    sorted_fits = sorted(best_exponential_fits, key=lambda f: f.a.confidence_level, reverse=True)
    
    # Generate x values for the fit curves (spanning the range of data with some padding)
    min_days = min(days_from_ref)
    max_days = max(days_from_ref)
    padding = (max_days - min_days) * 0.05
    x_days = np.linspace(min_days - padding, max_days + padding, 200)
    x_dates = [reference_date + datetime.timedelta(days=float(d)) for d in x_days]
    
    # Get observed values (same for all fits)
    a_obs = first_a_observed
    b_obs = first_b_observed
    
    # Plot confidence intervals for each fit
    colors = ['rgba(100, 149, 237, 0.3)', 'rgba(100, 149, 237, 0.2)', 'rgba(100, 149, 237, 0.15)', 
              'rgba(100, 149, 237, 0.1)', 'rgba(100, 149, 237, 0.08)']
    
    for i, fit in enumerate(sorted_fits):
        confidence_level = fit.a.confidence_level
        
        # Calculate upper and lower bounds for the confidence interval
        # For the interval, we use the extreme combinations of a and b
        # Upper bound: max of all combinations
        # Lower bound: min of all combinations
        
        y_combinations = []
        for a_val in [fit.a.lower, fit.a.upper]:
            for b_val in [fit.b.lower, fit.b.upper]:
                y_comb = a_val * np.exp(b_val * x_days)
                y_combinations.append(y_comb)
        
        y_upper = np.maximum.reduce(y_combinations)
        y_lower = np.minimum.reduce(y_combinations)
        
        color = colors[i % len(colors)]
        
        # Add confidence interval as a filled area
        fig.add_trace(go.Scatter(
            x=x_dates + x_dates[::-1],
            y=np.concatenate([y_upper, y_lower[::-1]]).tolist(),
            fill='toself',
            fillcolor=color,
            line=dict(color='rgba(255,255,255,0)'),
            hoverinfo='skip',
            showlegend=True,
            name=f'{int(confidence_level * 100)}% Confidence Interval'
        ))
    
    # Plot the best fit line (observed values)
    y_fit = a_obs * np.exp(b_obs * x_days)
    fig.add_trace(go.Scatter(
        x=x_dates,
        y=y_fit.tolist(),
        mode='lines',
        line=dict(color='blue', width=2),
        name='Best Exponential Fit (y = a·exp(b·x))'
    ))
    
    # Determine text positions to minimize overlap
    # Strategy: alternate positions based on index and check for nearby points
    positions = []
    sorted_indices = sorted(range(len(days_from_ref)), key=lambda i: (days_from_ref[i], context_lengths[i]))
    
    for idx, i in enumerate(sorted_indices):
        # Check nearby points and alternate positions
        x_val = days_from_ref[i]
        y_val = context_lengths[i]
        
        # Find nearby points
        nearby_above = 0
        nearby_below = 0
        for j in sorted_indices:
            if i != j:
                x_other = days_from_ref[j]
                y_other = context_lengths[j]
                # Consider points "nearby" if they're within a certain range
                x_range = (max_days - min_days) * 0.1
                if abs(x_val - x_other) < x_range:
                    if y_other > y_val:
                        nearby_above += 1
                    else:
                        nearby_below += 1
        
        # Position based on surrounding points and index
        if nearby_above > nearby_below:
            positions.append('bottom right')
        elif nearby_below > nearby_above:
            positions.append('top right')
        elif idx % 4 == 0:
            positions.append('top right')
        elif idx % 4 == 1:
            positions.append('bottom right')
        elif idx % 4 == 2:
            positions.append('top left')
        else:
            positions.append('bottom left')
    
    # Create final position list in original order
    text_positions = [''] * len(models)
    for idx, i in enumerate(sorted_indices):
        text_positions[i] = positions[idx]
    
    # Add scatter points for models
    fig.add_trace(go.Scatter(
        x=release_dates,
        y=context_lengths,
        mode='markers+text',
        marker=dict(size=8, color='red'),
        text=names,
        textposition=text_positions,
        textfont=dict(size=9),
        name='Models',
        hovertemplate='<b>%{text}</b><br>Release Date: %{x}<br>Context Length: %{y:,}<extra></extra>'
    ))
    
    # Update layout
    fig.update_layout(
        title='Context lengths of frontier models over time.',
        xaxis_title='Release Date',
        yaxis_title='Context Length',
        yaxis_type='log',
        hovermode='closest',
        legend=dict(
            yanchor='top',
            y=0.99,
            xanchor='left',
            x=0.01
        )
    )
    
    # Save the figure
    fig.write_html(save_filename)
