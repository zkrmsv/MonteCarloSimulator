"""
Monte Carlo Simulator - Terminal CLI
Quantitative finance tool for modeling risk.
"""

import argparse
import json
import logging
import os
import sys
from pathlib import Path

from src.pi import PiSimulator
from src.coin import CoinSimulator
from src.blackjack import BlackjackSim, Strategy
from src.stock import StockSimulator
from src.viz import (
    plot_stock_simulation,
    plot_pi_simulation,
    plot_coin_results,
    plot_blackjack_results,
)
from src.logging_config import setup_logger

OUTPUT_DIR = Path("output/data")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_CONFIG = "config.json"


def load_config() -> dict:
    """Load config from file."""
    if os.path.exists(DEFAULT_CONFIG):
        with open(DEFAULT_CONFIG) as f:
            return json.load(f)
    return {}


def print_header(title: str) -> None:
    """Print a nice header."""
    print("\n" + "=" * 55)
    print(f"  {title}")
    print("=" * 55)


def print_stats(title: str, stats: dict) -> None:
    """Print statistics nicely."""
    print_header(title)
    for key, value in stats.items():
        if isinstance(value, float):
            print(f"  {key}: {value:.6f}" if abs(value) < 100 else f"  {key}: {value:,.2f}")
        else:
            print(f"  {key}: {value}")
    print("-" * 55)


def run_pi(args) -> None:
    """Run Pi estimation with visualization."""
    print_header("PI ESTIMATION")
    print(f"  Iterations: {args.iterations:,}")

    sim = PiSimulator(args.iterations)
    estimate = sim.run(verbose=False)
    stats = sim.get_stats()

    print(f"\n  Estimated Pi: {estimate:.6f}")
    print(f"  True Pi:     3.141592653589793")
    print(f"  Error:       {abs(estimate - 3.141592653589793):.6f}")
    ci_lower, ci_upper = sim.confidence_interval()
    print(f"  95% CI:      [{ci_lower:.6f}, {ci_upper:.6f}]")
    print("-" * 55)

    png_path = plot_pi_simulation(
        sim.x_coords,
        sim.y_coords,
        sim.in_circle,
        estimate,
        args.iterations,
    )
    print(f"  Saved: {png_path}")


def run_coin(args) -> None:
    """Run coin flip simulation with visualization."""
    print_header("COIN FLIP TEST")
    print(f"  Iterations: {args.iterations:,}")

    sim = CoinSimulator(args.iterations)
    sim.run()
    stats = sim.get_stats()

    heads = stats["heads"]
    tails = stats["tails"]
    total = heads + tails
    heads_pct = heads / total * 100
    tails_pct = tails / total * 100

    print(f"\n  Heads: {heads:,} ({heads_pct:.2f}%)")
    print(f"  Tails: {tails:,} ({tails_pct:.2f}%)")
    print(f"  Chi-Square: {stats['chi_square']:.4f}")
    print(f"  Conclusion: {'FAIR COIN' if stats['is_fair'] else 'POTENTIALLY UNFAIR'}")
    print("-" * 55)

    png_path = plot_coin_results(
        heads, tails,
        stats["is_fair"],
        stats["chi_square"],
        args.iterations,
    )
    print(f"  Saved: {png_path}")


def run_blackjack(args) -> None:
    """Run blackjack simulation with visualization."""
    strat_name = "Basic Strategy" if args.strategy == "basic" else "Card Counting (Hi-Lo)"
    print_header("BLACKJACK SIMULATION")
    print(f"  Strategy: {strat_name}")
    print(f"  Requested Hands: {args.hands:,}")

    sim = BlackjackSim(args.hands, Strategy.BASIC if args.strategy == "basic" else Strategy.CARD_COUNTING)
    sim.run()

    total = sim.wins + sim.losses + sim.pushes
    ev = (sim.profit / sim.mises * 100) if sim.mises > 0 else 0

    print(f"\n  Hands Played: {total:,}")
    print(f"  Wins: {sim.wins:,} ({sim.wins/total*100:.1f}%)")
    print(f"  Losses: {sim.losses:,} ({sim.losses/total*100:.1f}%)")
    print(f"  Pushes: {sim.pushes:,} ({sim.pushes/total*100:.1f}%)")
    print(f"  -" * 25)
    print(f"  Total Bet: ${sim.mises:,.0f}")
    print(f"  Net Profit: ${sim.profit:,.2f}")
    print(f"  Expected Value: {ev:.2f}%")
    print("-" * 55)

    png_path = plot_blackjack_results(
        args.strategy,
        total,
        sim.wins,
        sim.losses,
        sim.pushes,
        sim.profit,
        ev,
    )
    print(f"  Saved: {png_path}")


def run_stock(args) -> None:
    """Run stock simulation with visualization."""
    symbol = args.symbol.upper()

    model_desc = {
        "gbm": "Geometric Brownian Motion (GBM)",
        "jump-diffusion": "Jump-Diffusion (Merton)",
        "stress": "Stress Test (Historical Crashes)",
    }.get(args.model, args.model)
    
    print_header(f"STOCK SIMULATION: {symbol}")
    print(f"  Model: {model_desc}")
    print(f"  Days: {args.days}")
    print(f"  Paths: {args.paths:,}")

    import yfinance
    ticker = yfinance.Ticker(symbol)
    try:
        info = ticker.info
        company_name = info.get('shortName', info.get('longName', 'Unknown'))
        print(f"  Company: {company_name}")
    except:
        company_name = "Unknown"

    sim = StockSimulator(symbol, days=args.days, paths=args.paths, model=args.model)

    print(f"\n  Downloading data...", end=" ", flush=True)
    if not sim.download_data(start=args.start, end=args.end):
        print("FAILED")
        logging.error(f"Failed to download data for {symbol}")
        return
    print("OK")

    sim.calculate_metrics()
    sim.run(verbose=False)
    stats = sim.get_stats()

    import numpy as np
    final_prices = sim.simulated_prices[-1, :]
    pct_profit = np.sum(final_prices > sim.current_price) / len(final_prices) * 100

    print(f"\n  Current Price:  ${stats['current_price']:,.2f}")
    print(f"  -" * 25)
    print(f"  Daily Return:    {stats['daily_return_mean']:.4f}%")
    print(f"  Annual Vol:     {stats['annual_volatility']:.2f}%")
    print(f"  -" * 25)
    print(f"  Simulated Mean:  ${stats['simulated_mean']:,.2f}")
    print(f"  Simulated Std:   ${stats['simulated_std']:,.2f}")
    print(f"  VaR (95%):      {stats['var_95']:.2f}%")
    print(f"  VaR (99%):      {stats['var_99']:.2f}%")
    print("-" * 55)
    
    if args.model == "stress":
        print("  SCENARIOS TESTED:")
        scenarios = {
            "2008": "2008 Financial Crisis",
            "2020": "COVID-19 Crash",
            "2022": "2022 Bear Market",
            "black_monday": "1987 Black Monday",
            "dotcom": "2000 Dot-com Bust",
        }
        for key, name in scenarios.items():
            print(f"    - {name}")
    
    print(f"  P(Profit):      {pct_profit:.1f}%")
    print("-" * 55)

    png_path = plot_stock_simulation(
        symbol,
        sim.historical_prices.tolist(),
        sim.simulated_prices,
        sim.current_price,
        args.days,
        args.model,
    )
    print(f"  Saved: {png_path}")


def run_batch(args) -> None:
    """Run batch mode - N simulations."""
    print_header(f"BATCH MODE: {args.runs} runs")
    print(f"  Simulation: {args.sim}")
    print(f"  Iterations per run: {args.iterations:,}\n")

    import numpy as np

    if args.sim == "pi":
        estimates = []
        for i in range(args.runs):
            sim = PiSimulator(args.iterations)
            est = sim.run(verbose=False)
            estimates.append(est)

        estimates = np.array(estimates)
        print(f"  Mean: {np.mean(estimates):.6f}")
        print(f"  Std:  {np.std(estimates, ddof=1):.6f}")
        print(f"  Min:  {np.min(estimates):.6f}")
        print(f"  Max:  {np.max(estimates):.6f}")
        print(f"  True Pi: 3.141592653589793")

    elif args.sim == "coin":
        heads_pcts = []
        chi_sqs = []
        for _ in range(args.runs):
            sim = CoinSimulator(args.iterations)
            sim.run()
            stats = sim.get_stats()
            total = stats["heads"] + stats["tails"]
            heads_pcts.append(stats["heads"] / total * 100)
            chi_sqs.append(stats["chi_square"])

        print(f"  Heads%: Mean={np.mean(heads_pcts):.2f}, Std={np.std(heads_pcts, ddof=1):.2f}")
        print(f"  Chi-sq: Mean={np.mean(chi_sqs):.4f}, Std={np.std(chi_sqs, ddof=1):.4f}")
        print(f"  Fair runs: {sum(1 for c in chi_sqs if c < 3.84)}/{args.runs}")

    elif args.sim == "blackjack":
        evs = []
        for _ in range(args.runs):
            sim = BlackjackSim(args.iterations, Strategy.BASIC)
            sim.run(verbose=False)
            ev = (sim.profit / sim.mises * 100) if sim.mises > 0 else 0
            evs.append(ev)

        print(f"  EV%: Mean={np.mean(evs):.2f}, Std={np.std(evs, ddof=1):.2f}")
        print(f"  Min EV: {np.min(evs):.2f}%")
        print(f"  Max EV: {np.max(evs):.2f}%")


def main():
    parser = argparse.ArgumentParser(
        description="Monte Carlo Simulator - Terminal CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])

    config = load_config()

    subparsers = parser.add_subparsers(dest="command", required=True)

    pi_default = config.get("pi", {}).get("iterations", 10000)
    coin_default = config.get("coin", {}).get("iterations", 10000)
    bj_default = config.get("blackjack", {}).get("hands", 1000)

    pi_parser = subparsers.add_parser("pi", help="Pi estimation")
    pi_parser.add_argument("-i", "--iterations", type=int, default=pi_default)

    coin_parser = subparsers.add_parser("coin", help="Coin flip test")
    coin_parser.add_argument("-i", "--iterations", type=int, default=coin_default)

    bj_parser = subparsers.add_parser("blackjack", help="Blackjack simulation")
    bj_parser.add_argument("-i", "--hands", type=int, default=bj_default)
    bj_parser.add_argument("-s", "--strategy", default="basic", choices=["basic", "card-counting"])

    stock_parser = subparsers.add_parser("stock", help="Stock price simulation")
    stock_parser.add_argument("symbol", help="Stock ticker (e.g., AAPL)")
    stock_parser.add_argument("-d", "--days", type=int, default=252)
    stock_parser.add_argument("-p", "--paths", type=int, default=1000)
    stock_parser.add_argument("-m", "--model", default="gbm", choices=["gbm", "jump-diffusion", "stress"])
    stock_parser.add_argument("-s", "--start", default=None)
    stock_parser.add_argument("-e", "--end", default=None)

    batch_parser = subparsers.add_parser("batch", help="Batch mode - run N times")
    batch_parser.add_argument("-n", "--runs", type=int, default=10)
    batch_parser.add_argument("-i", "--iterations", type=int, default=pi_default)
    batch_parser.add_argument("sim", choices=["pi", "coin", "blackjack"])

    args = parser.parse_args()

    level = getattr(logging, args.log_level)
    setup_logger(level=level)

    if args.command == "pi":
        run_pi(args)
    elif args.command == "coin":
        run_coin(args)
    elif args.command == "blackjack":
        run_blackjack(args)
    elif args.command == "stock":
        run_stock(args)
    elif args.command == "batch":
        run_batch(args)


if __name__ == "__main__":
    main()