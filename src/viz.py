"""
Monte Carlo Visualization - Matplotlib PNG output.
Simple terminal-friendly charts saved to output/data/.
"""

import os
from typing import Literal

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap


OUTPUT_DIR = "output/data"
os.makedirs(OUTPUT_DIR, exist_ok=True)

COLORS = {
    "green": "#2ecc71",
    "red": "#e74c3c",
    "blue": "#3498db",
    "purple": "#9b59b6",
    "orange": "#e67e22",
    "gray": "#95a5a6",
    "dark": "#2c3e50",
}


def _setup_figure(figsize=(10, 6)):
    """Create a figure with nice styling."""
    fig, ax = plt.subplots(figsize=figsize, facecolor="white")
    ax.set_facecolor("#f8f9fa")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, alpha=0.3, linestyle="--")
    return fig, ax


def plot_stock_simulation(
    symbol: str,
    historical_prices: list,
    simulated_prices: np.ndarray,
    current_price: float,
    days: int,
    model: str = "gbm",
) -> str:
    """Save stock simulation PNG to output/data/."""
    symbol_clean = symbol.replace("-USD", "").replace("-", "")
    filepath = os.path.join(OUTPUT_DIR, f"{symbol_clean}_simulation.png")

    fig, axes = plt.subplots(2, 2, figsize=(14, 10), facecolor="white")
    model_name = "GBM" if model == "gbm" else "Jump-Diffusion"
    fig.suptitle(f"Monte Carlo Simulation: {symbol_clean} ({model_name})", fontsize=14, fontweight="bold")

    sim_arr = np.array(simulated_prices)

    ax1 = axes[0, 0]
    ax1.set_facecolor("#f8f9fa")
    num_paths = min(50, sim_arr.shape[1])
    for i in range(num_paths):
        color = COLORS["green"] if sim_arr[-1, i] >= current_price else COLORS["red"]
        ax1.plot(sim_arr[:, i], alpha=0.15, color=color, linewidth=0.5)

    pct5 = np.percentile(sim_arr, 5, axis=1)
    pct95 = np.percentile(sim_arr, 95, axis=1)
    pct50 = np.percentile(sim_arr, 50, axis=1)

    ax1.fill_between(range(len(pct5)), pct5, pct95, alpha=0.2, color=COLORS["blue"], label="90% CI")
    ax1.axhline(current_price, color=COLORS["dark"], linestyle="--", linewidth=1, label=f"Current ${current_price:.2f}")
    ax1.plot(pct50, color=COLORS["blue"], linewidth=2, label="Median")

    ax1.set_title("Price Paths", fontweight="bold")
    ax1.set_xlabel("Days")
    ax1.set_ylabel("Price ($)")
    ax1.legend(loc="upper left", fontsize=8)

    ax2 = axes[0, 1]
    ax2.set_facecolor("#f8f9fa")
    final_prices = sim_arr[-1, :]
    bins = 50
    ax2.hist(final_prices, bins=bins, color=COLORS["blue"], alpha=0.7, edgecolor="white")
    ax2.axvline(current_price, color=COLORS["dark"], linestyle="--", linewidth=2, label=f"Current ${current_price:.2f}")
    ax2.axvline(np.mean(final_prices), color=COLORS["orange"], linestyle="-", linewidth=2, label=f"Mean ${np.mean(final_prices):.2f}")

    ax2.set_title("Final Price Distribution", fontweight="bold")
    ax2.set_xlabel("Price ($)")
    ax2.set_ylabel("Frequency")
    ax2.legend(fontsize=8)

    above = np.sum(final_prices > current_price)
    pct_profit = above / len(final_prices) * 100
    ax2.text(0.95, 0.95, f"P(Profit): {pct_profit:.1f}%", transform=ax2.transAxes,
            ha="right", va="top", fontsize=10, fontweight="bold",
            color=COLORS["green"] if pct_profit > 50 else COLORS["red"])

    ax3 = axes[1, 0]
    ax3.set_facecolor("#f8f9fa")
    hist_prices = np.array(historical_prices)
    returns = np.diff(np.log(hist_prices)) * 100
    returns = returns[~np.isnan(returns) & ~np.isinf(returns)]

    ax3.hist(returns, bins=40, color=COLORS["purple"], alpha=0.7, edgecolor="white")
    ax3.axvline(0, color=COLORS["dark"], linestyle="--", linewidth=1)
    ax3.axvline(np.mean(returns), color=COLORS["orange"], linestyle="-", linewidth=2, label=f"Mean: {np.mean(returns):.2f}%")

    ax3.set_title("Daily Returns Distribution", fontweight="bold")
    ax3.set_xlabel("Return (%)")
    ax3.set_ylabel("Frequency")
    ax3.legend(fontsize=8)

    ax4 = axes[1, 1]
    ax4.set_facecolor("#f8f9fa")
    ax4.axis("off")

    stats_text = f"""SIMULATION STATISTICS

Symbol:         {symbol_clean}
Current Price:  ${current_price:.2f}
Simulated Days: {days}
Paths:          {sim_arr.shape[1]:,}

HISTORICAL DATA
Daily Vol:     {np.std(returns)*100:.2f}%
Annual Vol:     {np.std(returns)*np.sqrt(252)*100:.1f}%

FORECAST ({days} days)
Mean:          ${np.mean(final_prices):.2f}
Std Dev:       ${np.std(final_prices):.2f}
5th %ile:      ${np.percentile(final_prices, 5):.2f}
95th %ile:     ${np.percentile(final_prices, 95):.2f}

RISK METRICS
VaR (95%):     {np.percentile(returns, 5)*100:.2f}%
VaR (99%):     {np.percentile(returns, 1)*100:.2f}%
P(Profit):      {pct_profit:.1f}%"""

    ax4.text(0.1, 0.9, stats_text, transform=ax4.transAxes,
            fontsize=11, verticalalignment="top", fontfamily="monospace",
            bbox=dict(boxstyle="round", facecolor="#ecf0f1", alpha=0.8))

    plt.tight_layout()
    plt.savefig(filepath, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()

    return filepath


def plot_stock_combined(
    symbol: str,
    historical_prices: list,
    simulated_prices: np.ndarray,
    ohlc_data: list,
    current_price: float,
    days: int,
) -> str:
    """Save combined analysis PNG (wrapper for compatibility)."""
    return plot_stock_simulation(symbol, historical_prices, simulated_prices, current_price, days)


def plot_pi_simulation(
    x_coords: np.ndarray,
    y_coords: np.ndarray,
    in_circle: np.ndarray,
    estimate: float,
    iterations: int,
) -> str:
    """Save Pi estimation visualization."""
    filepath = os.path.join(OUTPUT_DIR, "pi_simulation.png")

    fig, axes = plt.subplots(1, 2, figsize=(14, 6), facecolor="white")
    fig.suptitle(f"Monte Carlo Pi Estimation ({iterations:,} points)", fontsize=14, fontweight="bold")

    inside_x = x_coords[in_circle]
    inside_y = y_coords[in_circle]
    outside_x = x_coords[~in_circle]
    outside_y = y_coords[~in_circle]

    ax1 = axes[0]
    ax1.set_facecolor("#1a1a2e")
    if len(inside_x) > 0:
        ax1.scatter(inside_x, inside_y, c=COLORS["green"], s=1, alpha=0.5, label="Inside")
    if len(outside_x) > 0:
        ax1.scatter(outside_x, outside_y, c=COLORS["red"], s=1, alpha=0.5, label="Outside")

    theta = np.linspace(0, np.pi / 2, 100)
    ax1.plot(np.cos(theta), np.sin(theta), color="white", linewidth=2)
    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, 1)
    ax1.set_aspect("equal")
    ax1.set_title("Points in Unit Square", fontweight="bold")
    ax1.legend(loc="upper right")
    ax1.set_xlabel("x")
    ax1.set_ylabel("y")

    ax2 = axes[1]
    ax2.axis("off")

    import math
    true_pi = math.pi
    error = abs(estimate - true_pi)

    avg = np.mean(in_circle)
    se = np.sqrt(avg * (1 - avg) / iterations)
    ci_lower = estimate - 1.96 * se
    ci_upper = estimate + 1.96 * se

    stats = f"""PI ESTIMATION RESULTS

Points:         {iterations:,}
Inside Circle: {np.sum(in_circle):,}
Outside:        {np.sum(~in_circle):,}
Ratio:          {np.sum(in_circle)/iterations:.6f}

ESTIMATED PI:   {estimate:.6f}
TRUE PI:       {true_pi:.6f}
ERROR:         {error:.6f}
ERROR %:       {error/true_pi*100:.4f}%

95% CI:        [{ci_lower:.6f}, {ci_upper:.6f}]"""

    ax2.text(0.1, 0.9, stats, transform=ax2.transAxes,
            fontsize=12, verticalalignment="top", fontfamily="monospace",
            bbox=dict(boxstyle="round", facecolor="#ecf0f1", alpha=0.8))

    plt.tight_layout()
    plt.savefig(filepath, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()

    return filepath


def plot_coin_results(
    heads: int,
    tails: int,
    is_fair: bool,
    chi_square: float,
    iterations: int,
) -> str:
    """Save coin flip visualization."""
    filepath = os.path.join(OUTPUT_DIR, "coin_simulation.png")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), facecolor="white")
    fig.suptitle(f"Coin Flip Simulation ({iterations:,} flips)", fontsize=14, fontweight="bold")

    ax1 = axes[0]
    ax1.set_facecolor("#f8f9fa")
    values = [heads, tails]
    labels = ["Heads", "Tails"]
    colors = [COLORS["blue"], COLORS["orange"]]
    bars = ax1.bar(labels, values, color=colors, edgecolor="white", linewidth=2)

    ax1.set_ylabel("Count")
    ax1.set_title("Results", fontweight="bold")

    for bar, val in zip(bars, values):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + iterations*0.01,
                f"{val:,}\n({val/iterations*100:.1f}%)", ha="center", va="bottom", fontsize=10)

    ax2 = axes[1]
    ax2.axis("off")

    fair_threshold = 3.84
    status = "FAIR" if is_fair else "UNFAIR"

    stats = f"""COIN FLIP RESULTS

Total Flips:   {iterations:,}
Heads:         {heads:,} ({heads/iterations*100:.2f}%)
Tails:         {tails:,} ({tails/iterations*100:.2f}%)
Difference:    {abs(heads-tails):,}

STATISTICAL TEST
Chi-Square:    {chi_square:.4f}
Threshold:     {fair_threshold}
Status:        {status}

Note: χ² < 3.84 indicates a fair coin at 95% confidence"""

    ax2.text(0.1, 0.9, stats, transform=ax2.transAxes,
            fontsize=12, verticalalignment="top", fontfamily="monospace",
            bbox=dict(boxstyle="round", facecolor="#ecf0f1", alpha=0.8))

    plt.tight_layout()
    plt.savefig(filepath, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()

    return filepath


def plot_blackjack_results(
    strategy: str,
    hands_played: int,
    wins: int,
    losses: int,
    pushes: int,
    profit: float,
    ev_pct: float,
) -> str:
    """Save blackjack visualization."""
    filepath = os.path.join(OUTPUT_DIR, "blackjack_simulation.png")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), facecolor="white")
    fig.suptitle(f"Blackjack Simulation ({strategy})", fontsize=14, fontweight="bold")

    ax1 = axes[0]
    ax1.set_facecolor("#f8f9fa")
    values = [wins, losses, pushes]
    labels = ["Wins", "Losses", "Pushes"]
    colors = [COLORS["green"], COLORS["red"], COLORS["gray"]]
    bars = ax1.bar(labels, values, color=colors, edgecolor="white", linewidth=2)

    ax1.set_ylabel("Hands")
    ax1.set_title("Hand Outcomes", fontweight="bold")

    for bar, val in zip(bars, values):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + hands_played*0.01,
                f"{val:,}\n({val/hands_played*100:.1f}%)", ha="center", va="bottom", fontsize=10)

    ax2 = axes[1]
    ax2.axis("off")

    stats = f"""BLACKJACK RESULTS

Strategy:       {strategy}
Hands:         {hands_played:,}
Wins:          {wins:,} ({wins/hands_played*100:.1f}%)
Losses:        {losses:,} ({losses/hands_played*100:.1f}%)
Pushes:        {pushes:,} ({pushes/hands_played*100:.1f}%)

PROFIT/LOSS
Total Bet:     ${abs(profit)*2:,.0f}
Net Profit:    ${profit:,.2f}
Expected:     {ev_pct:.2f}%

Note: EV < 0 means the house has the edge"""

    color = COLORS["green"] if ev_pct > 0 else COLORS["red"]
    ax2.text(0.1, 0.9, stats, transform=ax2.transAxes,
            fontsize=12, verticalalignment="top", fontfamily="monospace",
            bbox=dict(boxstyle="round", facecolor="#ecf0f1", alpha=0.8))

    plt.tight_layout()
    plt.savefig(filepath, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()

    return filepath


def save_cumulative_plot(
    sim_type: Literal["pi", "coin", "blackjack", "stock"],
    data: dict,
) -> str:
    """Save or update cumulative data PNG. Overwrites previous."""
    
    if sim_type == "pi":
        return plot_pi_simulation(
            np.array(data.get("x_coords", [])),
            np.array(data.get("y_coords", [])),
            np.array(data.get("in_circle", [])).astype(bool),
            data.get("estimate", 0),
            data.get("iterations", 0),
        )
    
    elif sim_type == "coin":
        return plot_coin_results(
            data.get("heads", 0),
            data.get("tails", 0),
            data.get("is_fair", False),
            data.get("chi_square", 0),
            data.get("iterations", 0),
        )
    
    elif sim_type == "blackjack":
        return plot_blackjack_results(
            data.get("strategy", "basic"),
            data.get("hands_played", 0),
            data.get("wins", 0),
            data.get("losses", 0),
            data.get("pushes", 0),
            data.get("profit", 0),
            data.get("ev_pct", 0),
        )
    
    return ""