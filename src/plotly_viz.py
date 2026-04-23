"""
Interactive HTML visualizations using Plotly.
"""

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os

TRUE_PI = 3.141592653589793


def plot_pi_html(inside_x, inside_y, outside_x, outside_y, results, output_path="output/images/pi_interactive.html"):
    """Create interactive HTML visualization for Pi estimation."""
    os.makedirs("output/images", exist_ok=True)

    max_points = min(5000, len(inside_x), len(outside_x))

    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=("Convergence", "Point Distribution", "Spatial", "Error"),
        specs=[[{"type": "scatter"}, {"type": "bar"}],
               [{"type": "scatter"}, {"type": "scatter"}]]
    )

    cumulative = []
    running_sum = 0
    for i, r in enumerate(results):
        running_sum += r
        cumulative.append(4.0 * (running_sum / (i + 1)))

    step = max(1, len(cumulative) // 500)
    fig.add_trace(
        go.Scatter(x=list(range(len(cumulative)))[::step], y=cumulative[::step],
                   mode='lines', name='Estimate', line=dict(color='blue')),
        row=1, col=1
    )
    fig.add_hline(y=TRUE_PI, line_dash="dash", line_color="red", row=1, col=1)

    inside_count = np.sum(results)
    outside_count = len(results) - inside_count
    fig.add_trace(
        go.Bar(x=['Inside Circle', 'Outside Circle'], y=[inside_count, outside_count],
               marker_color=['#e74c3c', '#3498db']), row=1, col=2
    )

    theta = np.linspace(0, np.pi/2, 100)
    fig.add_trace(
        go.Scatter(x=np.cos(theta), y=np.sin(theta), mode='lines',
                   name='Circle', line=dict(color='black')), row=2, col=1
    )
    fig.add_trace(
        go.Scatter(x=[0,1,1,0,0], y=[0,0,1,1,0], mode='lines',
                   name='Square', line=dict(color='gray')), row=2, col=1
    )

    if len(inside_x) > 0:
        fig.add_trace(
            go.Scatter(x=inside_x[:max_points], y=inside_y[:max_points],
                       mode='markers', name='Inside', marker=dict(color='#e74c3c', size=3)),
            row=2, col=1
        )
    if len(outside_x) > 0:
        fig.add_trace(
            go.Scatter(x=outside_x[:max_points], y=outside_y[:max_points],
                       mode='markers', name='Outside', marker=dict(color='#3498db', size=3)),
            row=2, col=1
        )

    errors = [abs(c - TRUE_PI) for c in cumulative]
    fig.add_trace(
        go.Scatter(x=list(range(len(errors)))[::step], y=errors[::step],
                   mode='lines', name='Error', line=dict(color='green')), row=2, col=2
    )

    fig.update_layout(
        title=f"Pi Estimation (Final: {cumulative[-1]:.6f})",
        height=800, width=1000,
        showlegend=True
    )

    fig.update_xaxes(title_text="Iterations", row=1, col=1)
    fig.update_yaxes(title_text="Estimate", row=1, col=1)
    fig.update_xaxes(title_text="Count", row=1, col=2)
    fig.update_xaxes(title_text="X", row=2, col=1)
    fig.update_yaxes(title_text="Y", row=2, col=1)
    fig.update_xaxes(title_text="Iterations", row=2, col=2)
    fig.update_yaxes(title_text="Absolute Error", row=2, col=2)

    fig.write_html(output_path)

    return output_path


def plot_coin_html(results, stats, output_path="output/images/coin_interactive.html"):
    """Create interactive HTML visualization for coin flip."""
    os.makedirs("output/images", exist_ok=True)

    heads = int(np.sum(results == 'H'))
    tails = len(results) - heads

    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=("Distribution", "Comparison", "Running Totals", "Streaks")
    )

    fig.add_trace(
        go.Bar(x=['Heads', 'Tails'], y=[heads, tails],
               marker_color=['#2ecc71', '#e74c3c'], text=[heads, tails], textposition='outside'),
        row=1, col=1
    )

    expected = len(results) * 0.5
    fig.add_trace(
        go.Bar(x=['Observed', 'Expected'], y=[heads, expected],
               marker_color=['#3498db', '#95a5a6']), row=1, col=2
    )

    running_heads = np.cumsum(results == 'H')
    running_tails = np.cumsum(results == 'T')
    step = max(1, len(results) // 500)

    fig.add_trace(
        go.Scatter(x=list(range(len(results)))[::step], y=running_heads[::step],
                   mode='lines', name='Heads', line=dict(color='#2ecc71')), row=2, col=1
    )
    fig.add_trace(
        go.Scatter(x=list(range(len(results)))[::step], y=running_tails[::step],
                   mode='lines', name='Tails', line=dict(color='#e74c3c')), row=2, col=1
    )
    fig.add_trace(
        go.Scatter(x=list(range(len(results)))[::step],
                   y=[i*0.5 for i in range(len(results))][::step],
                   mode='lines', name='Expected', line=dict(color='gray', dash='dash')), row=2, col=1
    )

    from src.coin import CoinSimulator
    sim = CoinSimulator(len(results))
    sim.results = results
    heads_streaks = sim.calculate_streaks('H')

    max_streak = max(stats["max_heads_streak"], stats["max_tails_streak"], 1)
    streak_counts = [heads_streaks.count(i) for i in range(1, min(10, max_streak + 2))]

    fig.add_trace(
        go.Bar(x=list(range(1, len(streak_counts) + 1)), y=streak_counts,
               name='Streaks', marker_color='#2ecc71'), row=2, col=2
    )

    fig.update_layout(
        title=f"Coin Flip (Chi-sq: {stats['chi_square']:.4f})",
        height=800, width=1000
    )

    fig.write_html(output_path)

    return output_path


def plot_blackjack_html(wins, losses, pushes, profit, mises, strategy_name,
                        output_path="output/images/blackjack_interactive.html"):
    """Create interactive HTML visualization for blackjack."""
    os.makedirs("output/images", exist_ok=True)

    total = wins + losses + pushes
    ev = profit / mises * 100 if mises > 0 else 0

    fig = make_subplots(
        rows=1, cols=3,
        subplot_titles=("Win/Loss/Push", "Profit", "EV"),
        specs=[
            [{"type": "domain"}, {"type": "bar"}, {"type": "bar"}]
        ]
    )

    fig.add_trace(
        go.Pie(labels=['Wins', 'Losses', 'Pushes'], values=[wins, losses, pushes],
               marker_colors=['#2ecc71', '#e74c3c', '#f39c12'],
               textinfo='percent', hole=0.4), row=1, col=1
    )

    profit_color = '#2ecc71' if profit > 0 else '#e74c3c'
    fig.add_trace(
        go.Bar(x=['Profit'], y=[profit], marker_color=profit_color), row=1, col=2
    )

    fig.add_trace(
        go.Bar(x=['EV %'], y=[ev], marker_color=profit_color), row=1, col=3
    )

    fig.update_layout(
        title=f"Blackjack - {strategy_name}",
        height=500, width=1200,
        showlegend=True
    )

    fig.write_html(output_path)

    return output_path
